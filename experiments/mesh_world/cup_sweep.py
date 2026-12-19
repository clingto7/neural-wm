"""Diagnostic sampling of the same training-only joint objective."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from cup import GROUPS, load, simulator, source
from fit import centers
from matrix import Raster
from world import ACTIONS


@torch.no_grad()
def sweep(root):
    b = load(root)
    obs = torch.tensor(np.load(root / "sam.npz")["mask"], dtype=torch.float64)
    render = Raster(b)
    rows = []
    for group in GROUPS:
        sim = simulator(b, group)
        for mu in np.arange(14, 101) / 200:
            alpha = render(torch.tensor(sim(mu, ACTIONS["train"])))
            c = centers(alpha)
            for i, mask in enumerate(obs):
                intersection = (alpha * mask).sum((1, 2))
                iou = intersection / (
                    alpha.sum((1, 2)) + mask.sum((1, 2)) - intersection
                )
                loss = ((c - centers(mask)) ** 2).sum(1).mean() / 400 + 1 - iou.mean()
                rows.append(
                    {
                        "group": group,
                        "clip": i,
                        "mu": mu,
                        "loss": loss.item(),
                        "iou": iou.mean().item(),
                        "first": iou[0].item(),
                    }
                )
        for i in range(len(obs)):
            print(
                min(
                    (r for r in rows if r["group"] == group and r["clip"] == i),
                    key=lambda r: r["loss"],
                )
            )
    (root / "sweep.json").write_text(
        json.dumps({"source": source(root), "rows": rows}, allow_nan=False, indent=2)
    )


if __name__ == "__main__":
    sweep(Path(sys.argv[1]))
