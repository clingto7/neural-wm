"""Offline evaluation only. Never feed trajectories into candidate selection."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cup_score import relative
from evaluate import stop
from identify import STEPS, STRATEGIES
from interventions import REPEAT, TEST, TRAIN
from physical import BASE, HI, LO, STARTS, World, sources
from series_reference import WORLDS, reference


def measure(q, target, hull, action):
    delta = np.linalg.norm(q[:, :3] - target[:, :3], axis=1) * 100
    angle = np.rad2deg((relative(q) * relative(target).inv()).magnitude())
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_matrix()
    pts = hull @ rotation.transpose(0, 2, 1) + q[:, None, :3]
    return {
        "cm": np.sqrt(np.mean(delta**2)),
        "deg": np.sqrt(np.mean(angle**2)),
        "end_cm": delta[-1],
        "stop_frames": stop(q) - stop(target)
        if max(stop(q), stop(target)) < len(q) - 1
        else None,
        "floor_mm": max(0.0, -1000 * pts[:, :, 2].min()),
        "wall_mm": None
        if action.wall is None
        else max(0.0, 1000 * (pts[:, :, 1].max() - action.wall)),
    }


def evaluate(root, folder, modes, perturb, actions, filename):
    b = dict(np.load(root / "cup.npz"))
    sim = World(b)
    rows = []
    source = sources(root)
    for i, (mu, mass) in enumerate(WORLDS):
        for j, a in enumerate(TRAIN):
            np.testing.assert_array_equal(
                reference(b, i, a), np.load(root / f"poses-{i * len(TRAIN) + j}.npy")
            )
        refs = {k: reference(b, i, a) for k, a in actions.items()}
        for start in STARTS:
            initial = BASE.copy()
            initial[0] = start
            if perturb:
                initial[3:] = [1.15, 0.0, 0.0, -0.006, 0.006]
            for mode in ["default", *modes]:
                x = initial
                if mode != "default":
                    f = json.loads((folder / f"{i}-{start}-{mode}.json").read_text())
                    assert (
                        f["source"] == source
                        and f.get("case", "base")
                        == ("base" if not perturb else folder.name)
                        and f["scene"] == i
                        and f["strategy"] == mode
                    )
                    np.testing.assert_array_equal(initial, f["initial"])
                    x = np.array(f["x"])
                    n = STRATEGIES[mode]
                    assert f["calls"] == 1 + STEPS * (2 * n + 3)
                    assert (
                        np.diff([f["start_loss"]] + [r["loss"] for r in f["trace"]])
                        <= 0
                    ).all()
                    np.testing.assert_array_equal(x[n:], initial[n:])
                    assert (x >= LO).all() and (x <= HI).all()
                tracks = sim.rollout(x, actions.values(), visual=False)
                hull = sim.hull * [x[3], x[3], 1] + np.r_[x[6:8] - x[4:6], 0.0]
                tests = {
                    k: measure(q, refs[k], hull, a)
                    for q, (k, a) in zip(tracks, actions.items(), strict=True)
                }
                rows.append(
                    {
                        "strategy": mode,
                        "scene": i,
                        "start": start,
                        "x": x.tolist(),
                        "mu_error": abs(x[0] - mu),
                        "kg_error": abs(x[1] - mass),
                        "test": tests,
                        "motion_cm": np.mean(
                            [r["cm"] for k, r in tests.items() if k != "still"]
                        ),
                        "motion_deg": np.mean(
                            [r["deg"] for k, r in tests.items() if k != "still"]
                        ),
                    }
                )
    for mode in ["default", *modes]:
        subset = [r for r in rows if r["strategy"] == mode]
        print(
            mode,
            *(
                round(np.mean([r[k] for r in subset]).item(), 4)
                for k in ("mu_error", "kg_error", "motion_cm", "motion_deg")
            ),
            "wall",
            round(
                np.mean(
                    [
                        t["cm"]
                        for r in subset
                        for k, t in r["test"].items()
                        if actions[k].wall
                    ]
                ).item(),
                3,
            ),
        )
    (folder / filename).write_text(
        json.dumps(
            {
                "actions": {k: asdict(a) for k, a in actions.items()},
                "source": source,
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for filename, actions in [("scores.json", TEST), ("repeat.json", REPEAT)]:
        for case in ["base", *sys.argv[2:]]:
            print(filename, case)
            folder = root if case == "base" else root / case
            modes = (
                list(STRATEGIES)
                if case == "base"
                else ["D3", "D4", "joint", "staged", "adaptive", "local"]
            )
            evaluate(root, folder, modes, case != "base", actions, filename)
