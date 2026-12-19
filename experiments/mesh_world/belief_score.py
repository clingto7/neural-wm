"""Offline-only checks of class-independent fits, local ambiguity and restart spread."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay

from belief import ANCHOR, com_projector
from physical import STARTS, sources
from reconstruct import digest
from series_reference import WORLDS
from tangent import hi, lo, names, scale


def iou(a, b):
    return float(np.mean((a & b).sum((-2, -1)) / (a | b).sum((-2, -1))))


def score(root):
    obs = np.load(root / "observations.npz")
    labels = np.load(root / "labels.npy")
    b = np.load(root / "cup.npz")
    assert b["low"] == digest(root / "low.glb")
    expected = sources(root)
    sam = np.load(root / "sam.npz")["mask"]
    xyz = b["local_vertices"] + b["center"]
    q = (xyz - obs["eye"]) @ obs["camera"].T @ obs["k"].T
    y, x = np.indices(labels.shape[-2:])
    proj = Delaunay(q[:, :2] / q[:, 2:]).find_simplex(np.stack([x, y], -1) + 0.5) >= 0
    ref = np.load(root / "series.npy")
    truth = ref[0, 0, :3] - b["center"]
    print(
        root.name,
        "sam, hull overlap",
        iou(labels, sam),
        iou(labels[0, 0], proj),
        "com mm",
        truth * 1000,
    )

    def read(shard, label):
        r = json.loads((root / f"fit-{shard}-{label}.json").read_text())
        assert r["source"] == expected and tuple(r["anchor"]) == ANCHOR
        assert r["scene"] == shard // 2 and r["start"] == STARTS[shard % 2]
        assert tuple(r["names"]) == names and np.array_equal(r["scale"], scale)
        P = np.array(r["weak_projector"])
        np.testing.assert_allclose(P @ P, P, atol=1e-8)
        x = np.array(r["x"])
        bounded = x.copy()
        if label == "inside":
            bounded[[4, 5, 8]] = 0.0
            np.testing.assert_allclose(
                com_projector(b["local_vertices"])(x.copy(), x), x, atol=1e-10
            )
        assert ((bounded >= lo) & (bounded <= hi)).all()
        assert len(r["history"]) == 12 and r["loss"] <= r["history"][0]["loss"] + 0.0001
        return r

    results = {
        "sam": iou(labels, sam),
        "hull": iou(labels[0, 0], proj),
        "truth_offset": truth.tolist(),
    }
    for label in ("inside", "joint", "svd", "zlow", "zhigh", "ilow", "ihigh"):
        rows = [read(i, label) for i in range(4)]
        x = np.array([r["x"] for r in rows])
        target = np.repeat(WORLDS, 2, axis=0)
        err = np.abs(x[:, :2] - target).mean(0)
        weak = np.mean([np.diag(r["weak_projector"]) for r in rows], 0)
        metrics = [
            np.mean([r["history"][0]["loss"] for r in rows]),
            np.mean([r["loss"] for r in rows]),
            *err,
            np.mean(abs(x[:, 8] - truth[2])) * 1000,
        ]
        results[label] = {
            "initial_loss_muerr_kgerr_zerrmm": metrics,
            "com_error_mm": float(
                np.linalg.norm(x[:, [4, 5, 8]] - truth, axis=1).mean() * 1000
            ),
            "weak": weak.tolist(),
            "x": x.tolist(),
        }
        if label in ("joint", "svd", "inside"):
            print(label, np.round(metrics, 5), "weak", weak.round(2))
    for key, k in [("z", 8), ("i", 2)]:
        a, b = [np.array(results[key + n]["x"]) for n in ("low", "high")]
        gap = np.abs(b[:, k] - a[:, k])
        print(key, "paired gap", gap.round(5), gap.mean())
        results[key + "_gap"] = gap.tolist()
    # Operational ambiguity only. Not a posterior confidence interval.
    results["compatible"] = []
    for i in range(2):
        runs = [
            read(shard, label)
            for shard in (2 * i, 2 * i + 1)
            for label in ("svd", "zlow", "zhigh", "ilow", "ihigh")
        ]
        best = min(r["loss"] for r in runs)
        survivors = [r for r in runs if r["loss"] <= best * 1.1]
        xs = np.array([r["x"] for r in survivors])
        results["compatible"].append(
            {
                "best_loss": best,
                "n": len(xs),
                "min": xs.min(0).tolist(),
                "max": xs.max(0).tolist(),
                "weak": np.mean(
                    [np.diag(r["weak_projector"]) for r in survivors], 0
                ).tolist(),
            }
        )
        print(i, len(xs), "ranges", np.ptp(xs, axis=0).round(5))
    (root / "metrics.json").write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        score(Path(folder))
