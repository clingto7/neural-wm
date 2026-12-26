"""Public-only video fitting with frozen starts and a shared physical vector."""
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as j
import numpy as np

import m32
from p17_full import checked_model, build, inputs
from p17_grad import parameters, material, SCALE, validate
from p17_video import loss_function, evidence
from p17_window import calibrate
from p17_window_check import load

# Two disjoint windows; supervise three frames in each, with a shared theta.
WINDOWS = ((1500, 2800), (2800, 3100))


def setup(saved, video, path, starts, *, observation_world=None, yaw=0., carry=False):
    sim, forward = build(checked_model(saved))
    world = observation_world or saved["world"]
    streams = []
    for start, (t, end) in zip(starts, WINDOWS, strict=True):
        if start.tick != t:
            raise ValueError("unexpected start")
        u = inputs(path, start, end)
        rows = evidence(world, video, start, end-t)[-3:]
        streams.append((j.asarray(start.xyz_wxyz), j.asarray(start.twist), u,
                        loss_function(world, video[0]["top"], rows)))

    if carry:
        if len(streams) != 2 or WINDOWS[0][1] != WINDOWS[1][0]:
            raise ValueError("carry requires two adjacent windows")
        streams[0] = (*streams[0][:2], np.concatenate([s[2] for s in paths]).reshape(2, 3, 7), streams[0][3])
    paths = streams[:1] if carry else streams

    def simulate(s, theta, xyz, twist, commands):
        poses, _, _ = forward(material(s, theta), xyz, twist, commands)
        result = poses[-501::100] if carry else poses[-201::100]
        if yaw:
            from mujoco.mjx._src.math import quat_mul
            inv = j.array([np.cos(yaw/2), 0., 0., -np.sin(yaw/2)])
            result = result.at[:,3:].set(jax.vmap(lambda q: quat_mul(q, inv))(result[:,3:]))
        return result

    def sensitivity(s, theta, xyz, twist, commands, v):
        return jax.jvp(lambda x: simulate(s, x, xyz, twist, commands), (theta,), (v,))[1]

    def objective(q):
        losses = j.stack([stream[3](poses) for stream, poses in zip(streams, q)])
        return j.mean(losses[:,:,1:4])

    predict = jax.jit(simulate)
    jvp = jax.jit(sensitivity)
    backward = jax.jit(jax.value_and_grad(objective))
    loss = jax.jit(objective)

    def evaluate(theta, active=()):
        validate(saved, sim, theta)
        poses = j.stack([predict(sim, theta, *s[:3]) for s in paths]).reshape(2, 3, 7)
        if not active:
            return float(loss(poses))
        value, adjoint = backward(poses)
        grad = np.zeros(14)
        for k in active:
            tangent = j.stack([jvp(sim, theta, *s[:3], np.eye(14)[k]*SCALE[k]) for s in paths]).reshape(2, 3, 7)
            grad[k] = float(j.sum(adjoint*tangent))
        return float(value), grad
    return evaluate


def fit(evaluate, x, active, steps, record):
    x = x.copy()
    initial = evaluate(x)
    if not np.isfinite(initial):
        raise ValueError("invalid initial loss")
    for it in range(steps):
        before, g = evaluate(x, active)
        norm = np.linalg.norm(g)
        if not np.isfinite(norm) or norm < 1e-12:
            raise ValueError("invalid or unexcited gradient")
        trials = []
        prev = x.copy()
        for radius in (.1, .02, .004, .0008, .00016, .000032, .0000064):
            candidate = prev-SCALE*radius*g/norm
            value = evaluate(candidate)
            accepted = bool(np.isfinite(value) and value < before-1e-12)
            trials.append(dict(radius=radius, loss=value, accepted=accepted))
            if accepted:
                x = candidate
                break
        record(dict(iteration=it, before=before, scaled_gradient=g.tolist(), trials=trials,
                    old=prev.tolist(), new=x.tolist()))
        if not accepted:
            break
    return dict(initial=initial, final=evaluate(x), theta=x.tolist())


def run(root, out, steps=2):
    data, video, path = load(root)
    saved = data["saved"]
    starts = [calibrate(saved["world"], data["rows"]+video, t, received=t) for t,_ in WINDOWS]
    evaluate = setup(saved, video, path, starts)
    reference = parameters(saved)
    out = Path(out)
    out.mkdir()
    for mode, active in (("all", list(range(14))), ("subset", [0,1,2,10,12])):
        for index in (0, 1):
            begin = time.monotonic()
            x = reference+index*SCALE*np.array([1,-1]*7)*.5
            name = f"{mode}-{index}"
            with (out/(name+".jsonl")).open("x") as f:
                def record(row):
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                record(dict(names=m32.NAMES, active=active, scale=SCALE.tolist(),
                            pins=[s.pin for s in starts], initial=x.tolist()))
                result = fit(evaluate, x, active, steps, record)
                record(result)
                print(name, result["initial"], result["final"], time.monotonic()-begin, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
