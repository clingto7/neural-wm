"""Frozen cross-intervention evaluation, with a truth-only reference path."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from cup import GROUPS, TESTS, load, shapes, simulator, source
from cup_reference import oracle
from evaluate import stop
from reconstruct import digest
from world import ACTIONS, INITIAL, MATERIALS


def rotations(q):
    return Rotation.from_quat(q[:, [4, 5, 6, 3]])


def relative(q):
    rot = rotations(q)
    return rot * rot[0].inv()


def compare(q, ref, geometry, floor):
    delta = np.linalg.norm(q[:, :3] - ref[:, :3], axis=1) * 100
    angle = np.rad2deg((relative(q) * relative(ref).inv()).magnitude())
    axis = rotations(q).as_matrix()[:, 2]
    bottoms = []
    for kind, center, size, yaw in geometry:
        if kind == "box":
            low = -np.abs(axis @ Rotation.from_euler("z", yaw).as_matrix()) @ size
        elif kind == "cylinder":
            low = (
                -np.abs(axis[:, 2]) * size[1]
                - np.linalg.norm(axis[:, :2], axis=1) * size[0]
            )
        else:
            low = (axis @ size.T).min(1)
        bottoms.append(q[:, 2] + axis @ center + low - floor)
    return {
        "cm": np.sqrt(np.mean(delta**2)),
        "end_cm": delta[-1],
        "deg": np.sqrt(np.mean(angle**2)),
        "end_deg": angle[-1],
        "penetration_mm": max(0.0, -1000 * np.min(bottoms)),
        "stop_frames": stop(q) - stop(ref)
        if max(stop(q), stop(ref)) < len(q) - 1
        else None,
    }


def score(root):
    b = load(root)
    masks = np.load(root / "sam.npz")["mask"]
    labels = np.load(root / "labels.npy")
    print("SAM", ((masks & labels).sum((2, 3)) / (masks | labels).sum((2, 3))).mean(1))
    refs = {}
    for i, mu in enumerate(MATERIALS):
        np.testing.assert_array_equal(
            oracle(mu, ACTIONS["train"]), np.load(root / f"poses-{mu}.npy")
        )
        refs[i] = {k: oracle(mu, v, r) for k, (v, r) in TESTS.items()}
    for group in GROUPS:
        path = root / f"{group}.json"
        data = json.loads(path.read_text())
        assert data["source"] == source(root) and data["group"] == group
        assert sorted((r["clip"], r["start"]) for r in data["rows"]) == [
            (i, s) for i in range(len(MATERIALS)) for s in INITIAL
        ]
        geom = shapes(b, group)
        sim = simulator(b, group)
        sim(0.25, ACTIONS["train"])
        times = []
        for row in data["rows"]:
            i = row["clip"]
            for method, m in [
                ("default", row["start"]),
                ("oracle", MATERIALS[i]),
                ("fit", row["mu"]),
            ]:
                tests = {}
                for k, (v, r) in TESTS.items():
                    t = perf_counter()
                    q = sim(m, v, offset=r)
                    times.append(1000 * (perf_counter() - t))
                    tests[k] = compare(q, refs[i][k], geom, b["floor"])
                row[method] = tests
        data["forward_ms"] = float(np.median(times))
        data["fit_hash"] = digest(path)
        (root / f"{group}-scores.json").write_text(
            json.dumps(data, allow_nan=False, indent=2)
        )
        print(
            group,
            round(data["forward_ms"], 1),
            "ms",
            sum(r["converged"] for r in data["rows"]),
            "converged",
        )
        for method in ("default", "oracle", "fit"):
            for spin in (False, True):
                tests = [
                    r[method][k]
                    for r in data["rows"]
                    for k, (_, offset) in TESTS.items()
                    if k != "still" and bool(offset) == spin
                ]
                print(
                    method,
                    spin,
                    *(
                        round(float(np.mean([t[key] for t in tests])), 3)
                        for key in ("cm", "deg", "end_cm", "end_deg")
                    ),
                    round(max(t["penetration_mm"] for t in tests), 3),
                )


if __name__ == "__main__":
    score(Path(sys.argv[1]))
