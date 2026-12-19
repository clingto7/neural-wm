"""Audit generated motion only. Never pass the result to the solver."""

import sys
from pathlib import Path

import numpy as np

from reconstruct import segment


def follow(root, weights):
    data = np.load(root / "follow.npz")
    masks = np.stack(
        [
            segment({"rgb": data["rgb"][None]}, weights, "cuda", seed=seed)[0]
            for seed in data["seeds"]
        ]
    )
    np.save(root / "generated.npy", masks)


def prepare(root):
    from PIL import Image

    from studio_check import read

    def align(mask):
        return np.array(
            Image.fromarray(mask)
            .crop((0, 6, 512, 313))
            .resize((640, 384), Image.Resampling.NEAREST)
        )

    rgb = read(root / "eden.mp4")
    paths = sorted(root.glob("entity-*"))
    seeds = np.stack([align(np.load(p / "sam.npz")["mask"][0, 0]) for p in paths])
    np.savez_compressed(root / "follow.npz", rgb=rgb, seeds=seeds)
    proxy = np.load(root / "xyz.npy")
    return np.stack(
        [[align(frame == i + 1) for frame in proxy] for i in range(len(paths))]
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv) > 2:
        follow(root, Path(sys.argv[2]))
    else:
        pred = prepare(root)
        if (root / "generated.npy").exists():
            for a, b in zip(pred, np.load(root / "generated.npy"), strict=True):
                iou = (a & b).sum((1, 2)) / (a | b).sum((1, 2))
                center = np.array(
                    [
                        np.linalg.norm(np.argwhere(x).mean(0) - np.argwhere(y).mean(0))
                        for x, y in zip(a, b, strict=True)
                    ]
                )
                print(
                    "IoU mean, center mean/max px",
                    iou.mean(),
                    center.mean(),
                    center.max(),
                )
