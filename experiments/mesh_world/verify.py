"""Audit material-independent initialization, source lineage, scores and proxy timing."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from reconstruct import digest
from world import ACTIONS, INITIAL, MATERIALS, H, N, W


def orange_top(path, transform):
    # Synthetic box only. Match the crop logged by RecordingManifestDataset.
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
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
    mask = (r - g > 35) & (g - b > 35) & (r > 90)
    if not mask.any((1, 2)).all():
        raise ValueError("orange top absent in at least one frame")
    return np.stack([np.argwhere(frame).mean(0) for frame in mask])


def verify(root, groups, backend):
    obs = np.load(root / "observations.npz")
    labels = np.load(root / "labels.npy")
    sam = np.load(root / "sam.npz")
    assert set(obs.files) == {"depth", "k", "eye", "camera", "rgb"}
    assert sam["source"] == digest(root / "observations.npz")
    assert sam["mask"].shape == labels.shape == (len(MATERIALS), N, H, W)
    assert np.array_equal(sam["mask"][0, 0], sam["mask"][1, 0])
    assert np.array_equal(obs["rgb"][0, 0], obs["rgb"][1, 0])
    assert sam["mask"].dtype == labels.dtype == bool
    iou = (labels & sam["mask"]).sum((2, 3)) / (labels | sam["mask"]).sum((2, 3))
    print("SAM IoU", iou.mean(1))
    if any(group.startswith("B") for group in groups):
        b = np.load(root / "body.npz")
        for k, f in [
            ("raw", "raw.glb"),
            ("low", "low.glb"),
            ("sam", "sam.npz"),
            ("source", "observations.npz"),
        ]:
            assert b[k] == digest(root / f), k
        vertices = b["local_vertices"]
        assert np.isfinite(vertices).all() and (b["half"] > 0).all()
        assert (
            4 <= len(b["faces"]) <= 512
            and b["faces"].min() >= 0
            and b["faces"].max() < len(vertices)
        )
        faces = b["faces"]
        edges = np.sort(np.stack((faces, np.roll(faces, 1, axis=1)), axis=-1), axis=-1)
        _, counts = np.unique(edges.reshape(-1, 2), axis=0, return_counts=True)
        assert np.all(counts == 2), "open or non-manifold raster mesh"
        np.testing.assert_allclose(np.ptp(vertices, axis=0), b["half"] * 2)
        np.testing.assert_allclose(b["center"][2] - b["floor"], b["half"][2])
    for g in groups:
        data = json.loads((root / f"{g}-{backend}-scores.json").read_text())
        fit = json.loads((root / f"{g}-{backend}.json").read_text())
        assert data["source"] == digest(root / "observations.npz")
        assert data["masks"] == digest(
            root / ("sam.npz" if g.endswith("2") else "labels.npy")
        )
        assert data["geometry"] == (
            "known" if g.startswith("A") else digest(root / "body.npz")
        )
        assert data["group"] == g and data["backend"] == backend
        assert len(data["rows"]) == len(MATERIALS)
        for mu, rows, original in zip(
            MATERIALS, data["rows"], fit["rows"], strict=True
        ):
            assert {(r["method"], r.get("start")) for r in rows} == {
                ("analytic", None)
            } | {
                (m, s) for m in ["default", "center", "mask", "joint"] for s in INITIAL
            }
            for r, o in zip(rows, original, strict=True):
                assert set(r["test"]) == set(ACTIONS) - {"train"}
                assert all(r[k] == v for k, v in o.items())
                assert 0.07 <= r["mu"] <= 0.5 and 0 <= r["train_iou"] <= 1
                np.testing.assert_allclose(
                    r["moving_cm"],
                    np.mean([v["cm"] for k, v in r["test"].items() if k != "still"]),
                )
                if r["method"] == "joint":
                    print(
                        g,
                        mu,
                        r["start"],
                        round(r["mu"], 5),
                        round(r["moving_cm"], 3),
                        r["converged"],
                    )
    for filename, count in [("observed.mp4", 31), ("proxy.mp4", 25), ("eden.mp4", 25)]:
        path = root / filename
        if not path.exists():
            if filename == "eden.mp4":
                continue
            raise FileNotFoundError(path)
        frames = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "csv=p=0",
                str(path),
            ]
        )
        assert int(frames) == count
    if (root / "eden.mp4").exists():
        proxy = orange_top(root / "proxy.mp4", "crop=512:307:0:6:exact=1,scale=640:384")
        generated = orange_top(root / "eden.mp4", "null")
        delta = np.linalg.norm(generated - proxy, axis=1)
        print(
            "orange top centroid deviation px (mean, max, peak frame)",
            delta.mean(),
            delta.max(),
            delta.argmax(),
        )
    video = root / "video"
    src = json.loads((video / "source.json").read_text())
    assert src["fit"] == digest(root / f"{src['group']}-{src['backend']}-scores.json")
    assert digest(root / "proxy.mp4") == digest(video / "recording.mp4")
    motion = np.load(video / "geometry.npz")
    np.testing.assert_allclose(motion["t"], np.arange(25) / 24)
    assert np.all(motion["mask"].any((1, 2))) and np.all(motion["depth"] > 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--groups", nargs="+", default=["A1", "A2", "B1", "B2"])
    p.add_argument("--backend", default="cuda")
    a = p.parse_args()
    verify(a.root, a.groups, a.backend)
