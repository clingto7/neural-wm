import base64
import json
import math
from functools import lru_cache

import torch

if __package__:
    from . import bounce, sliding
else:
    import bounce
    import sliding


DTYPE = torch.float64
GRAVITY = 9.81
HZ = 240
ITERATIONS = 160
WIDTH, HEIGHT = 64, 40
METHODS = ("state", "rgb", "moment")
INITIAL = {"ball": ((0.2,), (0.55,), (0.93,)),
           "block": ((2., 0.25), (1.1, 0.11), (2.8, 0.39))}
BOUNDS = {"ball": ((0.02, 0.98),), "block": ((1., 3.), (0.05, 0.45))}
TARGET = {"ball": (0.7634,), "block": (1.33, 0.196)}
CALIBRATION = {"ball": (2.,), "block": (sliding.ACTIONS["A"], sliding.ACTIONS["B"])}
TESTS = {"ball": bounce.HOLDOUT, "block": sliding.HOLDOUT}
SAMPLES = {"ball": list(range(24, 721, 24)), "block": [120, 240]}


def tensor(values):
    return torch.as_tensor(values, dtype=DTYPE)


def bounce_height(times, height, restitution):
    hit = math.sqrt(2 * height / GRAVITY)
    elapsed = (times - hit).clamp_min(0)
    duration = 2 * hit * restitution / (1 - restitution)
    remaining = (1 - elapsed / duration).clamp_min(1e-14)
    completed = torch.floor(remaining.log() / restitution.log())
    scale = restitution ** completed
    local = elapsed - duration * (1 - scale)
    speed = GRAVITY * hit * restitution * scale
    rebound = (speed * local - 0.5 * GRAVITY * local.square()).clamp_min(0)
    return torch.where(times < hit, height - 0.5 * GRAVITY * times.square(),
                       torch.where(elapsed < duration, rebound, 0.))


def slide_position(times, action, mass, friction):
    force, duration, initial_speed = action
    drag = friction * GRAVITY
    acceleration = force / mass - drag
    driven = times.clamp_max(duration)
    driven = torch.minimum(driven, initial_speed / (-acceleration).clamp_min(1e-12))
    distance = initial_speed * driven + 0.5 * acceleration * driven.square()
    speed = (initial_speed + acceleration * driven).clamp_min(0)
    coast = torch.minimum((times - duration).clamp_min(0), speed / drag)
    return distance + speed * coast - 0.5 * drag * coast.square()


def motion(scene, parameters, actions, frames):
    times = tensor(frames) / HZ
    solver = bounce_height if scene == "ball" else slide_position
    return torch.stack([solver(times, action, *parameters) for action in actions])


def render(scene, positions):
    horizontal = torch.arange(WIDTH, dtype=DTYPE)
    vertical = torch.arange(HEIGHT, dtype=DTYPE)
    center = positions[..., None, None] * 10
    if scene == "ball":
        dx = horizontal - (WIDTH - 1) / 2
        dy = vertical[:, None] - (36 - center)
        opacity = torch.exp(-0.5 * (dx.square() + dy.square()) / 1.2 ** 2)
    else:
        dx = horizontal - (5 + center)
        dy = vertical[:, None] - 25
        opacity = torch.sigmoid((2 - dx.abs()) * 3) * torch.sigmoid((0.5 - dy.abs()) * 3)
    return opacity.unsqueeze(-1) * tensor([1., 0.45, 0.12])


def centroid(scene, images):
    intensity = images.mean(dim=-1)
    if scene == "ball":
        marginal = intensity.sum(dim=-1)
        axis = torch.arange(HEIGHT, dtype=DTYPE)
    else:
        marginal = intensity.sum(dim=-2)
        axis = torch.arange(WIDTH, dtype=DTYPE)
    return (marginal * axis).sum(dim=-1) / marginal.sum(dim=-1).clamp_min(1e-12)


def observation_loss(scene, method, positions, observation):
    if method == "state":
        return (positions - observation).square().mean()
    predicted = render(scene, positions)
    if method == "rgb":
        return (predicted - observation).square().mean()
    return ((centroid(scene, predicted) - centroid(scene, observation)) / 10).square().mean()


def objective(scene, method, parameters, observation):
    positions = motion(scene, parameters, CALIBRATION[scene], SAMPLES[scene])
    return observation_loss(scene, method, positions, observation)


def reference(scene, source, actions):
    frames = range(721 if scene == "ball" else 241)
    target = TARGET[scene]
    if source == "analytic":
        return motion(scene, tensor(target), actions, frames)
    factory = bounce.world if scene == "ball" else sliding.world
    with factory() as simulate:
        params = target[0] if scene == "ball" else target
        return torch.stack([tensor(simulate(action, params)) for action in actions])


def gradient_check(loss, start, scene, method, observation):
    params = start.clone().requires_grad_()
    gradient, = torch.autograd.grad(loss(params), params)
    epsilon = 1e-6
    numerical = torch.stack([(loss(start + delta) - loss(start - delta)) / (2 * epsilon)
                             for delta in epsilon * torch.eye(len(start), dtype=DTYPE)])
    positions = motion(scene, params, CALIBRATION[scene], SAMPLES[scene])
    detached = positions.detach().requires_grad_()
    cut_loss = observation_loss(scene, method, detached, observation)
    cut_grad, position_grad = torch.autograd.grad(cut_loss, (params, detached), allow_unused=True)
    chained, = torch.autograd.grad(positions, params, grad_outputs=position_grad)
    return dict(autograd=gradient.tolist(), finite=numerical.tolist(),
                cut_disconnected=cut_grad is None, chain_error=float((chained - gradient).abs().max()),
                max_error=float((gradient - numerical).abs().max()),
                passed=cut_grad is None and torch.allclose(gradient, chained)
                and torch.allclose(gradient, numerical, rtol=1e-4, atol=1e-8))


def optimize(loss, scene, start):
    low, high = tensor(BOUNDS[scene]).unbind(dim=1)
    params = torch.nn.Parameter(start.clone())
    optimizer = torch.optim.Adam([params], lr=0.035, eps=1e-12)
    path = []
    for step in range(ITERATIONS + 1):
        optimizer.zero_grad()
        value = loss(params)
        value.backward()
        if not torch.isfinite(value) or not torch.isfinite(params.grad).all():
            raise ArithmeticError("Nonfinite optimization step")
        path.append(dict(step=step, loss=value.item(), params=params.tolist(), grad=params.grad.tolist()))
        if step < ITERATIONS:
            optimizer.param_groups[0]["lr"] = 0.035 * (1 + math.cos(math.pi * step / ITERATIONS)) / 2
            optimizer.step()
            with torch.no_grad():
                params.clamp_(low, high)
    return path


@lru_cache(maxsize=12)
def setup(scene, source, method):
    positions = reference(scene, source, CALIBRATION[scene])[:, SAMPLES[scene]]
    observation = positions if method == "state" else render(scene, positions)
    return observation.detach()


@lru_cache(maxsize=12)
def grid(scene, source, method):
    observation = setup(scene, source, method)
    if scene == "ball":
        candidates = tensor([[index / 100] for index in range(2, 99)])
    else:
        candidates = torch.cartesian_prod(tensor(sliding.MASSES), tensor(sliding.FRICTIONS))
    values = [objective(scene, method, candidate, observation).item() for candidate in candidates]
    best = values.index(min(values))
    return dict(params=candidates[best].tolist(), loss=values[best], calls=len(values))


def test_errors(scene, parameters, expected):
    predicted = motion(scene, tensor(parameters), TESTS[scene], range(expected.shape[1]))
    errors = 100 * (predicted - expected).square().mean(dim=1).sqrt()
    return dict(per_action_cm=errors.tolist(), mean_cm=float(errors.mean()))


def run(scene, source, method, index):
    observation = setup(scene, source, method)

    def loss(parameters):
        return objective(scene, method, parameters, observation)

    start = tensor(INITIAL[scene][index])
    check = gradient_check(loss, start, scene, method, observation)
    path = optimize(loss, scene, start)
    best = min(path, key=lambda item: item["loss"])
    baseline = grid(scene, source, method)
    expected = reference(scene, source, TESTS[scene])
    candidates = dict(initial=start.tolist(), adam=best["params"], grid=baseline["params"],
                      truth=TARGET[scene])
    scores = {name: test_errors(scene, params, expected) for name, params in candidates.items()}
    return dict(scene=scene, source=source, method=method, index=index, check=check, path=path,
                best=best, grid=baseline, scores=scores, target=TARGET[scene])


def evaluate():
    for source in ("analytic", "bullet"):
        for scene in INITIAL:
            for method in METHODS:
                for index in range(len(INITIAL[scene])):
                    result = run(scene, source, method, index)
                    result["last"] = result.pop("path")[-1]
                    print(json.dumps(result), flush=True)


def demo(scene, source, method, index, test):
    if scene not in INITIAL or source not in ("analytic", "bullet") or method not in METHODS:
        raise ValueError
    if not 0 <= index < len(INITIAL[scene]) or not 0 <= test < len(TESTS[scene]):
        raise ValueError
    torch.set_num_threads(1)
    result = run(scene, source, method, index)
    actions = [TESTS[scene][test]]
    actual = reference(scene, source, actions)[0, ::12]
    frames = range(0, 12 * len(actual), 12)
    for item in result["path"]:
        positions = motion(scene, tensor(item["params"]), actions, frames)[0]
        item["positions"] = positions.tolist()

    def clip(positions):
        rgb = (render(scene, positions) * 255).round().byte().numpy()
        return [base64.b64encode(frame.tobytes()).decode() for frame in rgb]

    result.update(test=test, action=actions[0], actual=actual.tolist(), width=WIDTH, height=HEIGHT,
                  clips=[clip(actual), clip(tensor(result["path"][0]["positions"])),
                         clip(tensor(result["best"]["positions"]))])
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    evaluate()
