"""Offline-only. Score all frames after release against direct Blender labels."""

import json
import sys
from pathlib import Path

import numpy as np

from incremental import ORDERS
from physical import sources
from series_reference import WORLDS
from stream_replay import trajectory


def score(root, out):
    allrows = []
    for name in ("puck", "wedge", "taper"):
        folder = out / name
        f = root / name
        src = sources(f)
        data = np.load(folder / "replay.npz")
        pred = np.unpackbits(data["masks"], axis=-1).astype(bool)
        labels = np.load(f / "labels.npy").reshape(2, 4, *pred.shape[2:])
        for shard in range(4):
            xs = trajectory(folder, shard, src)
            np.testing.assert_array_equal(xs, data["xs"][shard])
            order = list(ORDERS[shard % 2])
            i = shard // 2
            target = labels[i, :, 1:]
            masks = pred[data["index"][shard]][:, :, :, 1:]
            iou = (
                (target & masks).sum((-2, -1)) / (target | masks).sum((-2, -1))
            ).mean(-1)
            for k, method in enumerate(("plain", "memory", "bank")):
                table = iou[:, k][:, order]
                learned = table[1:].diagonal()
                err = np.abs(xs[:, k, :2] - WORLDS[i])
                allrows.append(
                    {
                        "name": name,
                        "shard": shard,
                        "method": method,
                        "initial": table[0].mean(),
                        "final": table[-1].mean(),
                        "gain": (learned - table[:-1].diagonal()).mean(),
                        "drop": (learned[:-1] - table[-1, :3]).mean(),
                        "forget": np.maximum(0, learned[:-1] - table[-1, :3]).mean(),
                        "mu": err[-1, 0],
                        "kg": err[-1, 1],
                        "err": err.tolist(),
                        "iou": table.tolist(),
                    }
                )
    for key in ("all", "puck", "wedge", "taper", 0, 1):
        for method in ("plain", "memory", "bank"):
            rows = [
                r
                for r in allrows
                if r["method"] == method and key in ("all", r["name"], r["shard"] % 2)
            ]
            print(
                key,
                method,
                np.round(
                    [
                        np.mean([r[c] for r in rows])
                        for c in (
                            "initial",
                            "final",
                            "gain",
                            "drop",
                            "forget",
                            "mu",
                            "kg",
                        )
                    ],
                    5,
                ),
            )
            if key in (0, 1) and method == "memory":
                print("error curve", np.round(np.mean([r["err"] for r in rows], 0), 4))
    (out / "scores.json").write_text(json.dumps(allrows, allow_nan=False))


if __name__ == "__main__":
    score(*map(Path, sys.argv[1:]))
