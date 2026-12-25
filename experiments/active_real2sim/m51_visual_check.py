"""Offline development check on the public #67 estimate only."""
import argparse
import json
import resource
from pathlib import Path

import numpy as np
import torch

from m51_visual import build, gradient, render


def check(world, size, backend):
    gpu = backend == "gsplat"
    cloud = build(world)
    base = torch.tensor([*world["origin_m"], 1, 0, 0, 0],
                        dtype=torch.float32 if gpu else torch.float64,
                        device="cuda" if gpu else "cpu")
    x, y, z = world["origin_m"]
    c, s = np.cos(.21), np.sin(.21)
    camera = dict(K=[[2*size, 0, size/2], [0, 2*size, size/2], [0, 0, 1]],
                  world_T_camera=[[1, 0, 0, x+.015], [0, -c, s, y-.65*s],
                                  [0, -s, -c, z+.65*c], [0, 0, 0, 1]])

    def project(p):
        return render(cloud, p, camera, (size, size), backend=backend)

    rgb, depth, target = project(base)
    p = base + base.new_tensor([.009, -.006, .004, 0, .04, -.03, .07])

    def evaluate(mask, **kwargs):
        return gradient(cloud, p, camera, mask, backend=backend, **kwargs)

    status, grad = evaluate(target)
    if status != "ok":
        raise RuntimeError(status)

    def loss(at):
        return (project(at)[2]-target).square().mean()

    steps = p.new_tensor(([2e-4]*3+[.002]*4) if gpu else [1e-6]*7)
    fd = torch.stack([(loss(p+d)-loss(p-d))/(2*h) for d, h in zip(steps.diag(), steps)])
    errors = [(a-b).norm()/b.norm() for a, b in
              ((grad[:3], fd[:3]), (grad[3:], fd[3:]))]
    missing = evaluate(target*0)[0]
    hidden = evaluate(target, occluder=torch.full_like(target, .1))[0]
    result = dict(status=status, backend=backend, torch=torch.__version__, size=size,
                  camera=camera, pose=base.tolist(), perturbed=p.tolist(), count=len(cloud["local"]),
                  grad=grad.tolist(), fd=fd.tolist(), relative=[float(e) for e in errors],
                  missing=missing, hidden=hidden, foreground=int((target>.5).sum()),
                  peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated() if gpu else None)
    if (not all(e < (.15 if gpu else 1e-4) for e in errors)
            or missing != "no_foreground" or hidden != "occluded"
            or not result["foreground"] or not torch.isfinite(rgb).all()
            or not (depth[target>.5] > 0).all()):
        raise RuntimeError(result)
    return result, dict(rgb=rgb.cpu().numpy(), depth_m=depth.cpu().numpy(),
                        alpha=target.cpu().numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--size", type=int, default=48)
    parser.add_argument("--backend", choices=["torch", "gsplat"], default="torch")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir()
    result, arrays = check(json.loads(args.snapshot.read_text())["world"], args.size, args.backend)
    np.savez(args.out/"view.npz", **arrays)
    (args.out/"result.json").write_text(json.dumps(result, indent=2))
    print(result["count"], result["relative"], result["missing"], result["hidden"])
