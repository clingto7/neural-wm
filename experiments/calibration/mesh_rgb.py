"""4C-2/3: RGB-only optimization with nvdiffrast and explicit pose VJP."""
import argparse
import json
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn.functional as F

from free_box import BOUNDS, FRAMES, HALF, HZ, STARTS, TARGET, TEST, TRAIN, score, simulator


def analytic(p, actions):
    """Translation-only control. Lever is disabled; motion stays forward."""
    t = jnp.arange(121)/HZ
    f, duration, v, _ = actions.T[:, :, None]
    active = jnp.minimum(t, duration/HZ)
    x = v*t + f/p[0]*active*(t-active/2) - .5*9.81*p[1]*t**2
    z = jnp.zeros_like(x)
    return jnp.stack([x, z, z+.05, z+1, z, z, z], axis=-1)


def project(q):
    signs = q.new_tensor([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                          [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    v = (signs*q.new_tensor(HALF)).expand(len(q), -1, -1)
    w, u = q[:, None, 3:4], q[:, None, 4:].expand_as(v)
    r = 2*torch.cross(u, v, dim=-1)
    world = q[:, None, :3] + v + w*r + torch.cross(u, r, dim=-1)
    x, y, z = world.unbind(-1)
    return torch.stack(((x-.9)/1.4, (.8*y+.6*(z-.05))/.7, .6*y-.8*z,
                        torch.ones_like(x)), -1).contiguous()


class Renderer:
    def __init__(self):
        import nvdiffrast.torch as dr
        self.dr = dr
        self.ctx = dr.RasterizeCudaContext()
        self.faces = torch.tensor([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                                   [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]],
                                  dtype=torch.int32, device="cuda")
        self.colors = torch.tensor([[.4,.15,.1],[.6,.2,.1],[.55,.3,.2],[.4,.2,.2],
                                    [.95,.4,.15],[1.,.85,.3],[.3,.8,.9],[.25,.4,.95]],
                                   device="cuda")

    def __call__(self, q):
        vertices = project(q.reshape(-1, 7))
        rast, _ = self.dr.rasterize(self.ctx, vertices, self.faces, resolution=[96, 192])
        colors = self.colors[None].expand(len(vertices), -1, -1).contiguous()
        rgb, _ = self.dr.interpolate(colors, rast, self.faces)
        return self.dr.antialias(rgb, rast, vertices, self.faces).permute(0, 3, 1, 2)


def loss_rgb(a, b):
    delta = a-b
    return 100*sum(F.avg_pool2d(delta, k).square().mean() for k in (1, 4, 12))


def objective(render, sensitivity, rgb):
    def value_grad(p):
        jac, poses = sensitivity(p)
        q = torch.tensor(np.asarray(poses), device=rgb.device, dtype=rgb.dtype, requires_grad=True)
        loss = loss_rgb(render(q), rgb)
        g, = torch.autograd.grad(loss, q)
        # Only the small pose gradient travels back to the CPU.
        grad = g.detach().cpu().double().numpy().ravel() @ np.asarray(jac).reshape(-1, 2)
        if not np.all(np.isfinite(grad)) or not torch.isfinite(loss):
            raise FloatingPointError("invalid pose or physics gradient")
        return loss.item(), grad
    return value_grad


def run(label, sim, render):
    def sample(p):
        return sim(p, TRAIN)[:, FRAMES]

    def aux(p):
        q = sample(p)
        return q, q

    sensitivity = jax.jit(jax.jacfwd(aux, has_aux=True))
    evaluate = jax.jit(lambda p: sim(p, TEST))
    forward = jax.jit(sample)

    def images(p):
        return render(torch.tensor(np.asarray(forward(p)), device="cuda", dtype=torch.float32))

    rgb = images(TARGET).detach()
    fun = objective(render, sensitivity, rgb)
    ref = evaluate(TARGET)
    for start in STARTS:
        loss, grad = fun(start)
        direction = grad/max(np.linalg.norm(grad), 1e-12)
        downhill = loss_rgb(images(start-.001*direction), rgb).item()
        uphill = loss_rgb(images(start+.001*direction), rgb).item()
        t = perf_counter()
        result = minimize(fun, start, jac=True, method="L-BFGS-B", bounds=list(zip(*BOUNDS)),
                          options=dict(maxiter=45, ftol=1e-12, gtol=1e-7))
        elapsed = perf_counter()-t
        print(json.dumps(dict(model=label, start=start.tolist(), grad=grad.tolist(),
                              directional=[downhill, loss, uphill], fit=result.x.tolist(),
                              loss=fun(result.x)[0], calls=result.nfev, status=result.message,
                              seconds=elapsed, before=score(evaluate(start), ref),
                              after=score(evaluate(result.x), ref))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["analytic", "mjx", "both"], default="both")
    args = parser.parse_args()
    renderer = Renderer()
    if args.model != "mjx":
        run("analytic", analytic, renderer)
    if args.model != "analytic":
        run("mjx", simulator(), renderer)
