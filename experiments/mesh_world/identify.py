"""Frozen-vision black-box sensitivity experiment. Fits have no oracle input."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from interventions import TRAIN
from matrix import Raster
from physical import BASE, HI, LO, NAMES, SCALE, STARTS, World, sources

FRAMES = (0, 1, 2, 3, 4, 5, 7, 9, 12, 16, 22, 30)
STRATEGIES = {
    "D1": 1,
    "D2": 2,
    "D3": 3,
    "D4": 4,
    "joint": 8,
    "staged": 8,
    "adaptive": 8,
    "local": 8,
}
STEPS = 12
PROBE = 0.06


def features(mask):
    mass = mask.sum((-1, -2)).clamp_min(1.0)

    def center(m):
        return (m @ torch.arange(m.shape[-1], device=m.device, dtype=m.dtype)) / mass

    xy = torch.stack([center(mask.sum(-2)), center(mask.sum(-1))], -1)
    # Discount fixed projection error, preserve rotation-dependent silhouettes.
    pooled = torch.nn.functional.avg_pool2d(mask.flatten(0, 1)[:, None], 4).reshape(
        *mask.shape[:2], -1
    )
    return torch.cat([(xy - xy[:, :1]) / 12.0, pooled / 8.0], -1)[:, 1:]


class Objective:
    def __init__(self, root, case):
        self.case = case
        b = dict(np.load(root / "cup.npz"))
        self.world = World(b)
        sam = np.load(root / "sam.npz")
        self.source = sources(root)
        if sam["source"] != self.source["observations.npz"]:
            raise ValueError("unmatched masks")
        self.obs = features(
            torch.as_tensor(sam["mask"][:, FRAMES], device="cuda", dtype=torch.float32)
        )
        self.render = Raster(b)

    @torch.no_grad()
    def residual(self, x, scene):
        q = self.world.rollout(x, TRAIN)[:, FRAMES]
        mask = self.render(
            torch.as_tensor(q.reshape(-1, 7), device="cuda", dtype=torch.float32)
        )
        pred = features(mask.reshape(len(TRAIN), len(FRAMES), *mask.shape[-2:]))
        residual = (
            (pred - self.obs[scene * len(TRAIN) : (scene + 1) * len(TRAIN)])
            .cpu()
            .numpy()
            .reshape(len(TRAIN), -1)
            .astype(float)
        )
        if self.case == "no_wall":
            residual[-1] = 0.0
        return residual


def proposal(jac, r, confidence, mode, n, iteration):
    cols = np.arange(n)
    if mode == "staged":
        cols = cols[: (1, 2, 3, 4, 8, 8)[iteration // 2]]
    if mode == "adaptive":
        # Gate by local directional agreement and observability, without action labels.
        norms = np.linalg.norm(jac, axis=0)
        cols = cols[(confidence > 0.25) & (norms > 0.01 * norms.max())]
    if mode == "local":
        strength = np.linalg.norm(jac, axis=0)
        cols = cols[strength > 0.01 * strength.max()]
    step = np.zeros(jac.shape[1])
    if not len(cols):
        return step, [], []
    u, s, vt = np.linalg.svd(jac[:, cols], full_matrices=False)
    inverse = s / (s * s + 0.12**2)
    if mode == "adaptive":
        inverse[s < 0.04 * s.max()] = 0.0
    step[cols] = -vt.T @ (inverse * (u.T @ r))
    return step / max(1.0, np.max(abs(step)) / 0.65), cols.tolist(), s.tolist()


def solve(obj, scene, initial, mode):
    n = STRATEGIES[mode]
    x = initial.copy()
    evaluate = lambda point: obj.residual(point, scene)
    residual = evaluate(x)
    cost = lambda r: float(np.sum(r * r) / len(TRAIN) / (len(FRAMES) - 1))
    first = loss = cost(residual)
    trace = []
    for it in range(STEPS):
        plus = []
        minus = []
        for i in range(n):
            dx = np.zeros_like(x)
            dx[i] = SCALE[i] * PROBE
            hi = np.minimum(x + dx, HI)
            lo = np.maximum(x - dx, LO)
            plus.append(
                (evaluate(hi) - residual).ravel()
                / max((hi[i] - x[i]) / SCALE[i], 1e-12)
            )
            minus.append(
                (residual - evaluate(lo)).ravel()
                / max((x[i] - lo[i]) / SCALE[i], 1e-12)
            )
        a, b = np.stack(plus, 1), np.stack(minus, 1)
        confidence = (a * b).sum(0) / np.maximum(
            np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0), 1e-12
        )
        at_bound = (x[:n] == HI[:n]) | (x[:n] == LO[:n])
        jac = (a + b) / (2 - at_bound.astype(int))
        confidence[at_bound] = 1.0
        weights = None
        if mode == "local":
            # Use two-sided agreement separately for each observable block.
            left, right = [z.reshape(len(TRAIN), -1, n) for z in (a, b)]
            energy = np.sum(left**2 + right**2, axis=1)
            agree = 2 * np.sum(left * right, axis=1) / np.maximum(energy, 1e-12)
            weights = np.clip(agree, 0.1, 1.0)
            weights[:, at_bound] = 1.0
            jac = (jac.reshape(len(TRAIN), -1, n) * weights[:, None, :]).reshape(-1, n)
        step, active, s = proposal(jac, residual.ravel(), confidence, mode, n, it)
        trials = []
        for scale in (1.0, 0.4, 0.12):
            point = x.copy()
            point[:n] = np.clip(x[:n] + scale * step * SCALE[:n], LO[:n], HI[:n])
            err = evaluate(point)
            trials.append((cost(err), point, err))
        best = min(trials, key=lambda t: t[0])
        accepted = best[0] < loss
        if accepted:
            loss, x, residual = best
        trace.append(
            {
                "loss": loss,
                "x": x.tolist(),
                "active": active,
                "weights": None if weights is None else weights.tolist(),
                "sv": s,
                "cos": confidence.tolist(),
                "accepted": accepted,
                "sensitivity": np.linalg.norm(
                    jac.reshape(len(TRAIN), -1, n), axis=1
                ).tolist(),
            }
        )
    return {
        "scene": scene,
        "strategy": mode,
        "initial": initial.tolist(),
        "x": x.tolist(),
        "start_loss": first,
        "loss": loss,
        "calls": 1 + STEPS * (2 * n + 3),
        "trace": trace,
    }


def run(root, selected, case):
    folder = root if case == "base" else root / case
    folder.mkdir(exist_ok=True)
    obj = Objective(root, case)
    assert len(obj.obs) % len(TRAIN) == 0
    for scene in range(len(obj.obs) // len(TRAIN)):
        for start in STARTS:
            initial = BASE.copy()
            initial[0] = start
            if case != "base":
                initial[3:] = [1.15, 0.0, 0.0, -0.006, 0.006]
            for mode in selected:
                t = perf_counter()
                row = solve(obj, scene, initial, mode)
                row.update(
                    case=case,
                    source=obj.source,
                    names=NAMES,
                    seconds=perf_counter() - t,
                )
                print(
                    scene,
                    start,
                    mode,
                    np.round(row["x"], 4),
                    round(row["loss"], 4),
                    round(row["seconds"], 1),
                    flush=True,
                )
                (folder / f"{scene}-{start}-{mode}.json").write_text(
                    json.dumps(row, allow_nan=False, indent=2)
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument(
        "--methods", nargs="+", choices=list(STRATEGIES), default=list(STRATEGIES)
    )
    p.add_argument("--case", choices=["base", "shift", "no_wall"], default="base")
    args = p.parse_args()
    run(args.root, args.methods, args.case)
