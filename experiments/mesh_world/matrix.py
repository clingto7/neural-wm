"""Fit isolated geometry/supervision pairs. Run scoring separately on Mac."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import ConvexHull

from evaluate import score
from fit import CORNERS, analytic, camera_space, fit, project, silhouette
from reconstruct import digest
from world import ACTIONS, HALF, INITIAL, MATERIALS, START, F, H, W, bullet, simulator


def body(root, group):
    if group[0] == "A":
        return {
            "local_vertices": CORNERS,
            "faces": ConvexHull(CORNERS).simplices,
            "half": HALF,
            "center": START,
            "yaw": 0.0,
            "floor": 0.0,
        }
    b = dict(np.load(root / "body.npz"))
    if b["source"] != digest(root / "observations.npz") or b["sam"] != digest(
        root / "sam.npz"
    ):
        raise ValueError("geometry and observations disagree")
    return b


def engine(b, cone="pyramidal"):
    return simulator(
        b["half"], b["center"], float(b["yaw"]), cone=cone, floor=float(b["floor"])
    )


class Raster:
    def __init__(self, b):
        import nvdiffrast.torch as dr

        self.dr = dr
        self.ctx = dr.RasterizeCudaContext()
        self.faces = torch.tensor(
            b["faces"].copy(), dtype=torch.int32, device="cuda"
        ).contiguous()
        self.vertices = b["local_vertices"]

    def __call__(self, q):
        # Row zero maps to negative NDC y. Input uses optical depth, y down.
        cam = camera_space(q, self.vertices).to(device="cuda", dtype=torch.float32)
        x, y, z = cam.unbind(-1)
        clip = torch.stack(
            [2 * F * x / W, 2 * F * y / H, z * 1.01 - 0.1, z], -1
        ).contiguous()
        rast, _ = self.dr.rasterize(self.ctx, clip, self.faces, resolution=[H, W])
        alpha = (rast[..., 3:4] > 0).float()
        return self.dr.antialias(alpha, rast, clip, self.faces)[..., 0].to(q)


def calibrate(root, group, backend):
    b = body(root, group)
    sim = engine(b)
    if group[1] == "2":
        sam = np.load(root / "sam.npz")
        if sam["source"] != digest(root / "observations.npz"):
            raise ValueError("mismatched RGB clips")
        masks = sam["mask"]
    else:
        masks = np.load(root / "labels.npy")
    if backend == "cuda":
        render = Raster(b)
    else:

        def render(q):
            return silhouette(project(q, b["local_vertices"]))

    out = []
    for i, arr in enumerate(masks):
        mask = torch.tensor(arr, dtype=torch.float64)
        rows = [
            {
                "method": "analytic",
                "mu": analytic(mask, ACTIONS["train"], b["center"][2]),
            }
        ]
        for start in INITIAL:
            rows.append({"method": "default", "start": start, "mu": start})
            for mode in ("center", "mask", "joint"):
                r = fit(sim, mask, mode, start, render)
                print(group, i, start, mode, r["mu"], r["status"], flush=True)
                rows.append(dict(method=mode, start=start, **r))
        for row in rows:
            pred = render(torch.tensor(sim(row["mu"], ACTIONS["train"]))) > 0.5
            obs = mask.bool()
            row["train_iou"] = float(
                ((pred & obs).sum((1, 2)) / (pred | obs).sum((1, 2))).mean()
            )
        out.append(rows)
    result = {
        "group": group,
        "backend": backend,
        "source": digest(root / "observations.npz"),
        "geometry": digest(root / "body.npz") if group.startswith("B") else "known",
        "masks": digest(root / ("sam.npz" if group.endswith("2") else "labels.npy")),
        "rows": out,
    }
    (root / f"{group}-{backend}.json").write_text(
        json.dumps(result, allow_nan=False, indent=2)
    )


def evaluate(root, group, backend):
    result = json.loads((root / f"{group}-{backend}.json").read_text())
    b = body(root, group)
    if (
        result["source"] != digest(root / "observations.npz")
        or result["masks"]
        != digest(root / ("sam.npz" if group.endswith("2") else "labels.npy"))
        or (group.startswith("B") and result["geometry"] != digest(root / "body.npz"))
    ):
        raise ValueError("stale fit")
    sim = engine(b)
    for mu, rows in zip(MATERIALS, result["rows"], strict=True):
        refs = {k: bullet(mu, v) for k, v in ACTIONS.items() if k != "train"}
        for row in rows:
            tests = {
                k: score(sim(row["mu"], ACTIONS[k]), ref, b["half"], b["floor"])
                for k, ref in refs.items()
            }
            row.update(
                test=tests,
                moving_cm=np.mean([v["cm"] for k, v in tests.items() if k != "still"]),
            )
            print(
                group,
                mu,
                row["method"],
                round(row["mu"], 4),
                round(row["moving_cm"], 3),
            )
    (root / f"{group}-{backend}-scores.json").write_text(
        json.dumps(result, allow_nan=False, indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "score"])
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=["A1", "A2", "B1", "B2"])
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    (calibrate if a.stage == "fit" else evaluate)(a.root, a.group, a.backend)
