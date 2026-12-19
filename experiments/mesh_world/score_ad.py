"""Offline-only checks and metrics for round E."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from interventions import REPEAT
from physical import STARTS, sources
from series_reference import WORLDS, reference
from tangent import base, hi, lo, scale, simulator


def score(root, out):
    b = dict(np.load(root / "cup.npz"))
    sim = simulator(b)
    expected = {**sources(root), "rule": "d1-arm-speed-com-height"}
    actions = [a for k, a in REPEAT.items() if k != "still"]
    refs = np.array([[reference(b, i, a) for a in actions] for i in range(2)])
    truth = refs[0, 0, 0, 2] - b["center"][2]
    print("z reference mm", 1000 * truth)

    def read(name):
        blob = json.loads((out / (name + ".json")).read_text())
        assert blob["source"] == expected
        return blob["data"]

    audit = np.array(list(read("audit").values()))
    print(
        "pose FD median/max",
        np.median(audit[:, :2], axis=0),
        audit[:, :2].max(0),
        "loss signs",
        sum(audit[:, 2] * audit[:, 3] > 0),
    )
    rows = []
    for method in ("fixed", "joint", "staged", "svd"):
        stats = []
        for i, (mu, mass) in enumerate(WORLDS):
            for start in STARTS:
                fit = read(f"{i}-{start}-{method}")
                assert (i, start, method) == (fit["scene"], fit["start"], fit["method"])
                h = fit["history"]
                assert len(h) == 12
                assert np.max(np.diff([t["loss"] for t in h] + [fit["loss"]])) < 1e-4
                x = np.array(fit["x"])
                assert ((x >= lo) & (x <= hi)).all()
                if method == "fixed":
                    assert x[-1] == 0
                q = np.stack([sim(x, a) for a in actions])
                np.testing.assert_allclose(
                    q[:, 0],
                    np.tile(np.r_[b["center"], 1, 0, 0, 0], (len(actions), 1)),
                    atol=1e-10,
                )
                rot = Rotation.from_quat(q[:, :, [4, 5, 6, 3]].reshape(-1, 4))
                com = q[:, :, :3] + rot.apply(x[[4, 5, 8]]).reshape(len(q), -1, 3)
                cm = (
                    100
                    * np.sqrt(((com - refs[i, :, :, :3]) ** 2).sum(-1).mean(-1)).mean()
                )
                stats.append(
                    [
                        h[0]["loss"],
                        fit["loss"],
                        abs(mu - x[0]),
                        abs(mass - x[1]),
                        1000 * x[-1],
                        1000 * abs(x[-1] - truth),
                        np.linalg.norm((x - base)[2:] / scale[2:]),
                        cm,
                        sum(t["rate"] == 0 for t in h),
                        np.mean([t["kept"] for t in h]),
                    ]
                )
                rows.append([method, i, start, *stats[-1]])
        print(
            method,
            np.round(np.mean(stats, 0), 6),
            "z",
            np.round(np.array(stats)[:, 4], 3),
            "loss",
            np.round(np.array(stats)[:, 1], 4),
        )
    probes = []
    for shard in range(4, 8):
        pair = []
        for z in (-0.006, 0.006):
            r = read(f"probe-{shard}-{z}")
            assert r["history"][0]["x"][-1] == z
            assert 4 + 2 * r["scene"] + STARTS.index(r["start"]) == shard
            pair.append([1000 * r["x"][-1], r["loss"]])
        probes.append(pair)
    print("height probes [mm,loss]", np.round(probes, 5))
    print("means", np.mean(probes, axis=0))
    (out / "metrics.json").write_text(
        json.dumps(
            {
                "columns": [
                    "method",
                    "scene",
                    "start",
                    "initial",
                    "loss",
                    "mu_abs",
                    "kg_abs",
                    "z_mm",
                    "z_abs_mm",
                    "drift",
                    "held_cm",
                    "rejected",
                    "kept",
                ],
                "rows": rows,
                "height_probes": probes,
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    score(*map(Path, sys.argv[1:]))
