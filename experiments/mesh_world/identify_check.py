"""Check the frozen-vision contract, playback and paired geometry controls."""

import json
import sys
from pathlib import Path

import numpy as np

from interventions import REPEAT, TEST, TRAIN
from physical import BASE, World, sources
from world import N


def audit(root):
    b = dict(np.load(root / "cup.npz"))
    np.testing.assert_array_equal(
        b["local_vertices"], np.load(root.parent / "cup/cup.npz")["local_vertices"]
    )
    assert sources(root)["cup.npz"] == sources_for_cup(root)
    m = np.load(root / "sam.npz")
    labels = np.load(root / "labels.npy")
    assert m["source"] == sources(root)["observations.npz"]
    assert m["mask"].shape == labels.shape and labels.shape[:2] == (8, N)
    iou = (labels & m["mask"]).sum((2, 3)) / (labels | m["mask"]).sum((2, 3))
    print("SAM mean IoU", iou.mean(1))
    sim = World(b)
    x = BASE.copy()
    x[1:] = [0.8, 0.85, 1.15, 0.003, -0.002, -0.006, 0.006]
    a = sim.rollout(x, TRAIN)
    np.testing.assert_allclose(
        a[:, 0, :3], np.tile(b["center"], (len(TRAIN), 1)), atol=1e-12
    )
    np.testing.assert_allclose(
        a[:, :1, 3:], np.tile([1.0, 0.0, 0.0, 0.0], (len(TRAIN), 1, 1))
    )
    np.testing.assert_array_equal(a, sim.rollout(x, TRAIN[::-1])[::-1])
    assert not set(TEST.values()).intersection(TRAIN) and not set(
        REPEAT.values()
    ).intersection(TRAIN)
    assert set(TEST.values()).intersection(REPEAT.values()) == {TEST["still"]}
    for folder in (root, root / "shift", root / "no_wall"):
        for filename in ("scores", "repeat", "directions"):
            data = json.loads((folder / (filename + ".json")).read_text())
            assert data["source"] == sources(root)
            for events in data["contact_steps"].values():
                for k, action in data["actions"].items():
                    assert bool(events[k]) == (action["wall"] is not None)
            assert len(data["rows"]) == (36 if folder == root else 28)
            for r in data["rows"]:
                assert set(r["test"]) == set(data["actions"])
                np.testing.assert_allclose(
                    r["motion_cm"],
                    np.mean([t["cm"] for k, t in r["test"].items() if k != "still"]),
                )
                if r["strategy"] == "joint":
                    assert set(r["reset_hull_cm"]) == set(r["test"])
            joint = [r for r in data["rows"] if r["strategy"] == "joint"]
            keys = [k for k, a in data["actions"].items() if a["wall"] is not None]
            print(
                folder.name,
                filename,
                "wall reset / learned cm",
                np.mean([r["reset_hull_cm"][k] for r in joint for k in keys]),
                np.mean([r["test"][k]["cm"] for r in joint for k in keys]),
            )


def sources_for_cup(root):
    from reconstruct import digest

    return digest(root.parent / "cup/cup.npz")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
