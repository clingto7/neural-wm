"""Oracle-only synthetic recordings. No reference parameters in observation file."""

import sys
from pathlib import Path

import numpy as np

from cup_reference import oracle
from interventions import TRAIN
from world import CAM, EYE, F, H, W

WORLDS = ((0.18, 0.82), (0.32, 1.18))


def reference(b, world, a, contacts=None):
    mu, mass = WORLDS[world]
    v = np.array(a.xy) / (mass if a.impulse else 1)
    return oracle(
        mu,
        v,
        a.arm,
        mass=mass,
        anchor=b["center"] if a.impulse else None,
        wall=a.wall,
        contacts=contacts,
        normal=getattr(a, "normal", (0, 1)),
    )


def prepare(root):
    b = np.load(root / "cup.npz")
    q = np.stack([reference(b, i, a) for i in range(len(WORLDS)) for a in TRAIN])
    np.save(root / "series.npy", q)
    for i, clip in enumerate(q):
        print(i, clip[-1, :3])
        np.save(root / f"poses-{i}.npy", clip)


def export(root):
    clips = [
        np.load(root / f"capture-{i}.npz") for i in range(len(WORLDS) * len(TRAIN))
    ]
    rgb = np.stack([c["rgb"] for c in clips])
    for i in range(len(clips)):
        np.testing.assert_array_equal(rgb[i, 0], rgb[i % len(TRAIN), 0])
    k = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
    np.savez_compressed(
        root / "observations.npz",
        depth=clips[0]["depth"],
        rgb=rgb,
        eye=EYE,
        camera=CAM,
        k=k,
    )
    np.save(root / "labels.npy", np.stack([c["mask"] for c in clips]))


if __name__ == "__main__":
    {"prepare": prepare, "export": export}[sys.argv[1]](Path(sys.argv[2]))
