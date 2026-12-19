"""Audit the isolated third-round inputs and scores. No selection on test data."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from cup import GROUPS, TESTS, load, source
from reconstruct import digest
from world import INITIAL, MATERIALS, N


def blue_centers(path, transform):
    # Color diagnostic for the synthetic blue mug, not a handle or rotation metric.
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            transform,
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    rgb = np.frombuffer(raw, dtype=np.uint8).reshape(25, 384, 640, 3)
    r, g, b = rgb.transpose(3, 0, 1, 2).astype(np.int16)
    mask = (b - r > 25) & (g - r > 12)
    assert mask.any((1, 2)).all()
    return np.stack([np.argwhere(frame).mean(0) for frame in mask])


def check(root):
    b = load(root)
    sam = np.load(root / "sam.npz")
    assert sam["source"] == b["source"]
    o = np.load(root / "observations.npz")
    assert set(o.files) == {"rgb", "k", "eye", "camera", "depth"}
    np.testing.assert_array_equal(o["rgb"][0, 0], o["rgb"][1, 0])
    np.testing.assert_array_equal(sam["mask"][0, 0], sam["mask"][1, 0])
    assert len(b["parts"]) == 4 and len(b["faces"]) <= 1024
    assert np.linalg.eigvalsh(b["inertia"]).min() > 0
    assert sam["mask"].shape == o["rgb"].shape[:-1] and o["rgb"].shape[1] == N
    labels = np.load(root / "labels.npy")
    assert labels.shape == sam["mask"].shape
    sweep = json.loads((root / "sweep.json").read_text())
    assert sweep["source"] == source(root)
    assert len(sweep["rows"]) == len(GROUPS) * len(MATERIALS) * 87
    assert sum(bool(r) for _, r in TESTS.values()) == 4
    for g in GROUPS:
        scores = json.loads((root / f"{g}-scores.json").read_text())
        fit = root / f"{g}.json"
        assert scores["fit_hash"] == digest(fit) and scores["source"] == source(root)
        assert scores["group"] == g
        rows = scores["rows"]
        assert sorted((r["clip"], r["start"]) for r in rows) == [
            (i, s) for i in range(len(MATERIALS)) for s in INITIAL
        ]
        for r, original in zip(rows, json.loads(fit.read_text())["rows"], strict=True):
            assert all(r[k] == v for k, v in original.items())
            assert 0.07 <= r["mu"] <= 0.5
            for method in ("fit", "default", "oracle"):
                assert set(r[method]) == set(TESTS)
                for test in r[method].values():
                    assert np.isfinite(
                        [v for v in test.values() if v is not None]
                    ).all()
                    assert test["cm"] >= 0 and 0 <= test["deg"] <= 180
        grid = [
            min(
                (r for r in sweep["rows"] if r["group"] == g and r["clip"] == i),
                key=lambda r: r["loss"],
            )["mu"]
            for i in range(len(MATERIALS))
        ]
        print(
            g,
            "grid",
            grid,
            "abnormal",
            [(r["clip"], r["start"]) for r in rows if not r["converged"]],
        )
    video = root / "video"
    meta = json.loads((video / "source.json").read_text())
    assert meta["geometry"] == digest(root / "cup.npz") and meta["fit"] == digest(
        root / "C3.json"
    )
    assert digest(root / "proxy.mp4") == digest(video / "recording.mp4")
    track = np.load(video / "geometry.npz")
    np.testing.assert_allclose(track["t"], np.arange(25) / 24)
    if (root / "eden.mp4").exists():
        proxy = blue_centers(
            root / "proxy.mp4", "crop=512:307:0:6:exact=1,scale=640:384"
        )
        generated = blue_centers(root / "eden.mp4", "null")
        delta = np.linalg.norm(generated - proxy, axis=1)
        print(
            "blue centroid px (mean, max, frame)",
            delta.mean(),
            delta.max(),
            delta.argmax(),
        )
    assert track["mask"].any((1, 2)).all() and (track["depth"] > 0).all()


if __name__ == "__main__":
    check(Path(sys.argv[1]))
