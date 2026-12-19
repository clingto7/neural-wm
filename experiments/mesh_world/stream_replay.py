"""Audit snapshots after fitting finishes. Never feed these masks to the fitter."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from belief import ANCHOR
from incremental import ORDERS
from matrix import Raster
from physical import TRAIN, sources
from tangent import base, hi, lo, simulator
from world import N


def trajectory(folder, shard, src):
    row = json.loads((folder / f"{shard}.json").read_text())
    assert (
        row["scene"] == shard // 2
        and row["source"] == src
        and tuple(row["anchor"]) == ANCHOR
    )
    trace = row["trace"]
    assert tuple(t["clip"] for t in trace) == ORDERS[shard % 2]
    totals = {k: 0.0 for k in ("memory", "light", "heavy")}
    series = [[base] * 3]
    for t in trace:
        for key, previous in totals.items():
            state = t["rows"][key]
            totals[key] = previous + state["loss"]
            assert totals[key] == state["score"]
            assert np.linalg.eigvalsh(state["penalty"]).min() > -1e-6
        assert min(totals, key=totals.get) == t["winner"]
        series.append([t["rows"][k]["x"] for k in ("plain", "memory", t["winner"])])
    xs = np.array(series)
    if row.get("domain", "box") == "box":
        assert ((xs >= lo) & (xs <= hi)).all()
    else:
        assert (
            row["domain"] == "positive-hull"
            and np.isfinite(xs).all()
            and (xs[..., :4] > 0).all()
        )
    return xs


@torch.no_grad()
def replay(root, folder):
    b = dict(np.load(root / "cup.npz"))
    src = sources(root)
    sim = simulator(b, anchor=ANCHOR)
    raster = Raster(b)
    xs = np.stack([trajectory(folder, k, src) for k in range(4)])
    unique, index = np.unique(xs.reshape(-1, 9), axis=0, return_inverse=True)
    poses = []
    masks = []
    for x in unique:
        q = np.stack([sim(x, a) for a in TRAIN])
        np.testing.assert_allclose(
            q[:, 0], np.tile(np.r_[b["center"], 1, 0, 0, 0], (4, 1)), atol=1e-9
        )
        m = raster(
            torch.as_tensor(q.reshape(-1, 7), device="cuda", dtype=torch.float32)
        )
        mask = (m > 0.5).cpu().numpy()
        masks.append(np.packbits(mask.reshape(4, N, *mask.shape[1:]), axis=-1))
        poses.append(q)
    print(root.name, len(unique), flush=True)
    np.savez_compressed(
        folder / "replay.npz",
        xs=xs,
        index=index.reshape(xs.shape[:-1]),
        poses=poses,
        masks=masks,
    )


if __name__ == "__main__":
    replay(*map(Path, sys.argv[1:]))
