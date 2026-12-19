"""Fixed d1 clips, forward MJX Jacobian chained to reverse raster gradients."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from identify import FRAMES, features
from matrix import Raster
from physical import STARTS, TRAIN, sources
from tangent import base, hi, lo, names, scale, simulator


class Study:
    def __init__(self, root, *, anchor=None):
        self.src = sources(root)
        b = dict(np.load(root / "cup.npz"))
        self.sim = simulator(b, anchor=anchor)
        self.render = Raster(b)
        sam = np.load(root / "sam.npz")
        assert sam["source"] == self.src["observations.npz"]
        self.obs = features(
            torch.tensor(sam["mask"][:, FRAMES], device="cuda", dtype=torch.float32)
        ).reshape(2, 4, len(FRAMES) - 1, -1)

    def evaluate(self, x, i, grad=False):
        return self.residual(x, TRAIN, self.obs[i], grad)

    def residual(self, x, actions, target, grad):
        poses = [self.sim(x, a, grad) for a in actions]
        if grad:
            q, g = map(np.stack, zip(*poses))
            assert np.isfinite(g).all()
            np.testing.assert_allclose(g[:, 0], 0, atol=1e-12)
            g = g[:, FRAMES] * scale
        else:
            q = np.stack(poses)
        p = torch.tensor(
            q[:, FRAMES], device="cuda", dtype=torch.float32, requires_grad=grad
        )
        m = self.render(p.reshape(-1, 7))
        r = features(m.reshape(len(actions), len(FRAMES), *m.shape[-2:])) - target
        # Per-frame L2 norm preserves the full squared mask objective.
        z = torch.cat(
            [r[:, :, :2], torch.linalg.vector_norm(r[:, :, 2:], dim=-1, keepdim=True)],
            -1,
        )
        res = z.detach().cpu().double().numpy()
        if not grad:
            return res
        # First visual pose is constant. Remaining frames have independent renders.
        v = np.stack(
            [
                torch.autograd.grad(el.sum(), p, retain_graph=True)[0]
                .cpu()
                .numpy()[:, 1:]
                for el in z.unbind(-1)
            ],
            2,
        )
        return res, np.einsum("afkp,afpd->afkd", v, g[:, 1:]), q


def loss(r):
    return float((r * r).sum() / 44)


def fit(s, i, start, method, z=0.0, inertia=1.0, project=None):
    x = base.copy()
    x[-1] = z
    x[2] = inertia
    x[0] = start
    history = []
    for step in range(12):
        n = {"fixed": 8, "joint": 9, "staged": [1, 2, 3, 4, 8, 9][step // 2], "svd": 9}[
            method
        ]
        r, J, _ = s.evaluate(x, i, True)
        A = J.reshape(-1, 9)[:, :n]
        u, w, v = np.linalg.svd(A, full_matrices=False)
        keep = w >= w[0] * (0.03 if method == "svd" else 0)
        delta = -v.T @ ((u.T @ r.ravel()) * w * keep / (w * w + 0.01))
        dx = np.zeros(9)
        dx[:n] = delta / max(1, np.linalg.norm(delta))
        candidates = [(loss(r), 0.0, x)]
        for rate in [1.0, 0.4, 0.1]:
            trial = np.clip(x + rate * scale * dx, lo, hi)
            if project is not None:
                trial = project(trial, x + rate * scale * dx)
            candidates.append((loss(s.evaluate(trial, i)), rate, trial))
        _best, rate, new = min(candidates, key=lambda row: row[0])
        history.append(
            {
                "x": x.tolist(),
                "loss": loss(r),
                "rate": rate,
                "s": w.tolist(),
                "kept": int(keep.sum()),
                "z_strength": float(np.linalg.norm(J[..., 8])),
                "z_projection": float(np.linalg.norm(v[keep, -1])) if n == 9 else None,
            }
        )
        x = new
    end = s.evaluate(x, i)
    return {
        "scene": i,
        "start": start,
        "method": method,
        "history": history,
        "x": x.tolist(),
        "loss": loss(end),
        "clips": (end**2).sum((1, 2)).tolist(),
    }


def check(s):
    r, J, q = s.evaluate(base, 0, True)
    np.testing.assert_allclose(q, np.stack([s.sim(base, a) for a in TRAIN]), atol=1e-7)
    result = {}
    for k, name in enumerate(names):
        rows = []
        for h in [1e-6, 0.01]:
            d = np.eye(9)[k] * scale * h
            a, b = [np.stack([s.sim(base + t * d, c) for c in TRAIN]) for t in (1, -1)]
            if k == 0 and h == 1e-6:
                G = np.stack([s.sim(base, c, True)[1] for c in TRAIN]) * scale
            fd = (a - b) / (2 * h)
            err = np.linalg.norm(fd - G[..., k]) / max(
                1e-12, np.linalg.norm(fd), np.linalg.norm(G[..., k])
            )
            rows.append(float(err))
        ad = float(2 * (r * J[..., k]).sum() / 44)
        num = (loss(s.evaluate(base + d, 0)) - loss(s.evaluate(base - d, 0))) / (0.02)
        result[name] = [*rows, ad, num]
        print(name, result[name], flush=True)
    return result


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:3])
    out.mkdir(exist_ok=True)
    s = Study(root)

    s.src["rule"] = "d1-arm-speed-com-height"

    def save(name, data):
        (out / (name + ".json")).write_text(
            json.dumps({"source": s.src, "data": data}, allow_nan=False)
        )

    shard = int(sys.argv[3])
    if 4 <= shard < 8:
        i, idx = divmod(shard - 4, 2)
        for z in (-0.006, 0.006):
            row = fit(s, i, STARTS[idx], "joint", z)
            save(f"probe-{shard}-{z}", row)
            print(shard, z, row["x"][-1], row["loss"])
        sys.exit(0)
    if shard == 0:
        save("audit", check(s))
    for i in range(2):
        for idx, start in enumerate(STARTS):
            if 2 * i + idx != shard:
                continue
            for method in ("fixed", "joint", "staged", "svd"):
                row = fit(s, i, start, method)
                print(
                    i,
                    start,
                    method,
                    row["history"][0]["loss"],
                    row["loss"],
                    row["x"],
                    flush=True,
                )
                save(f"{i}-{start}-{method}", row)
