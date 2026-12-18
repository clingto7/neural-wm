"""Fit on one video, freeze all estimates, then score held-out interventions."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from fit import analytic, fit, objective, project, silhouette
from world import ACTIONS, FPS, HALF, INITIAL, MATERIALS, bullet, simulator


def stop(q):
    moving = np.flatnonzero(
        np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1) * FPS > 0.02
    )
    return int(moving[-1] + 1) if len(moving) else 0


def score(q, ref, half=HALF, floor=0.0):
    err = np.linalg.norm(q[:, :3] - ref[:, :3], axis=1)
    rot = Rotation.from_quat(q[:, [4, 5, 6, 3]])
    bottom = q[:, 2] - floor - np.abs(rot.as_matrix()[:, 2]) @ half
    return {
        "cm": 100 * np.sqrt(np.mean(err**2)),
        "end_cm": 100 * err[-1],
        "stop_frames": stop(q) - stop(ref)
        if max(stop(q), stop(ref)) < len(q) - 1
        else None,
        "penetration_mm": 1000 * max(0.0, -bottom.min()),
        "angle_deg": np.rad2deg((rot * rot[0].inv()).magnitude()).max(),
    }


def run(root):
    sim = simulator()
    results = []
    for mu in MATERIALS:
        mask = torch.tensor(
            np.load(root / f"capture-{mu}.npz")["mask"], dtype=torch.float64
        )
        rows = [{"method": "analytic", "mu": analytic(mask, ACTIONS["train"])}]
        for start in INITIAL:
            rows.append({"method": "default", "start": start, "mu": start})
            f = objective(sim, mask, "joint")
            h = 1e-5
            fd = (f([start + h])[0] - f([start - h])[0]) / (2 * h)
            grad = float(f([start])[1][0])
            print("gradient", mu, start, grad, fd)
            for mode in ("center", "mask", "joint"):
                result = fit(sim, mask, mode, start)
                print(mu, start, mode, result)
                rows.append(dict(method=mode, start=start, **result))
                if mode == "joint":
                    rows[-1].update(gradient=grad, finite_difference=fd)
        for row in rows:
            q = sim(row["mu"], ACTIONS["train"])
            pred = silhouette(project(torch.tensor(q))) > 0.5
            obs = mask.bool()
            row["train_iou"] = float(
                ((pred & obs).sum((1, 2)) / (pred | obs).sum((1, 2))).mean()
            )
        results.append({"reference": mu, "rows": rows})
    for group in results:
        for name, action in ACTIONS.items():
            if name == "train":
                continue
            ref = bullet(group["reference"], action)
            for row in group["rows"]:
                row.setdefault("test", {})[name] = score(sim(row["mu"], action), ref)
        for row in group["rows"]:
            row["moving_cm"] = np.mean(
                [s["cm"] for a, s in row["test"].items() if a != "still"]
            )
            print(
                group["reference"],
                row["method"],
                round(row["mu"], 4),
                round(row["moving_cm"], 4),
            )
    (root / "scores.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
