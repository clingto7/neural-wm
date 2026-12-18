"""Regression checks for the captured A1 run and a synthetic alignment fixture."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from fit import CORNERS, centers, project, silhouette
from geometry import align
from world import CAM, EYE, HALF, MATERIALS, START, F, H, N, W


def check(root):
    for mu in MATERIALS:
        capture = np.load(root / f"capture-{mu}.npz")
        masks = torch.tensor(capture["mask"]).double()
        assert capture["rgb"].shape == (N, H, W, 3)
        poses = torch.tensor(np.load(root / f"poses-{mu}.npy"))
        error = (centers(masks) - centers(silhouette(project(poses)))).norm(dim=1).max()
        print("max centroid discrepancy px", float(error))
        assert error < 0.5
        k = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
        # Arbitrary unit cube and oracle mask test geometry only. Not a B result.
        fit = align(capture["depth"], capture["mask"][0], k, EYE, CAM, np.sign(CORNERS))
        print("OBB fixture", fit["center"], fit["half"], fit["yaw"])
        np.testing.assert_allclose(fit["center"], START, atol=0.006)
        np.testing.assert_allclose(fit["half"], HALF, atol=0.006)
        assert abs(fit["yaw"]) < 0.05
    groups = json.loads((root / "scores.json").read_text())
    assert len(groups) == 2
    for group in groups:
        rows = group["rows"]
        assert len(rows) == 9
        for row in rows:
            if row["method"] != "joint":
                continue
            np.testing.assert_allclose(
                row["gradient"], row["finite_difference"], rtol=1e-4
            )
            assert abs(row["mu"] - group["reference"]) < 0.01
            assert row["test"]["still"]["end_cm"] < 0.05
            assert row["train_iou"] > 0.9
            assert row["moving_cm"] < next(
                r["moving_cm"]
                for r in rows
                if r["method"] == "default" and r["start"] == row["start"]
            )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
