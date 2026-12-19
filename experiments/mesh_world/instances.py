"""Estimate a dominant plane and discover separate object prompts from RGB-D."""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

from reconstruct import digest, segment, shape


def cloud(o):
    y, x = np.indices(o["depth"].shape)
    uv = np.stack([x + 0.5, y + 0.5, np.ones_like(x)], -1)
    return o["eye"] + o["depth"][..., None] * (
        uv @ np.linalg.inv(o["k"]).T @ o["camera"]
    )


def discover(o):
    p = cloud(o)
    valid = np.isfinite(p).all(-1) & (o["depth"] > 0)
    rng = np.random.default_rng(42)
    xyz = p[valid]
    samples = xyz[rng.integers(len(xyz), size=(192, 3))]
    n = np.cross(samples[:, 1] - samples[:, 0], samples[:, 2] - samples[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    d = np.sum(n * samples[:, 0], 1)
    tol = 0.003 * np.median(o["depth"][valid])
    dist = xyz[::19] @ n.T - d
    votes = (abs(dist) < tol).sum(0)
    votes[np.linalg.norm(n, axis=1) < 0.99] = 0
    best = votes.argmax()
    plane = xyz[abs(xyz @ n[best] - d[best]) < tol]
    center = plane.mean(0)
    normal = np.linalg.svd(plane - center, full_matrices=False)[2][-1]
    if normal @ (o["eye"] - center) < 0:
        normal = -normal
    height = (p - center) @ normal
    # Residual magnitude, without class, count, contact or sign assumptions.
    components, _count = ndimage.label(valid & (abs(height) > tol))
    seeds = [
        components == i
        for i, size in enumerate(np.bincount(components.ravel()))
        if i and size >= max(16, 0.0008 * valid.size)
    ]
    if not seeds:
        raise ValueError("no off-plane component")
    return normal, normal @ center, seeds


def run(root, weights):
    o = np.load(root / "observations.npz")
    normal, d, seeds = discover(o)
    print(normal, d, [s.sum() for s in seeds], flush=True)
    for i, seed in enumerate(seeds):
        path = root / f"entity-{i}"
        path.mkdir(exist_ok=True)
        masks = segment(o, weights / "sam", "cuda", seed=seed)
        np.savez_compressed(
            path / "sam.npz",
            mask=masks,
            source=digest(root / "observations.npz"),
            normal=normal,
            d=d,
        )
        print(path.name, masks.sum((-2, -1)), flush=True)
    for i in range(len(seeds)):
        path = root / f"entity-{i}"
        shape(o, np.load(path / "sam.npz")["mask"], weights / "hy", path)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
