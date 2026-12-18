"""Export calibrated, unlabeled RGB-D and two RGB-only motion clips."""

import sys
from pathlib import Path

import numpy as np

from world import CAM, EYE, MATERIALS, F, H, W


def export(source, output):
    clips = [np.load(source / f"capture-{mu}.npz") for mu in MATERIALS]
    rgb = np.stack([clip["rgb"] for clip in clips])
    depth = clips[0]["depth"]
    for i, c in enumerate(clips):
        np.testing.assert_array_equal(rgb[i, 0], rgb[0, 0])
        np.testing.assert_array_equal(c["depth"], depth)
    k = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
    np.savez_compressed(output, rgb=rgb, depth=depth, k=k, eye=EYE, camera=CAM)
    np.save(output.with_name("labels.npy"), np.stack([c["mask"] for c in clips]))


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
