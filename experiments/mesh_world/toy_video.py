"""Render independently fitted entities and send an empty text condition."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

from palette import BACKGROUND, color, raster
from pipeline import generate
from video import encode


def render(root):
    o = dict(np.load(root / "observations.npz"))
    bodies = [dict(np.load(p / "poses.npz")) for p in sorted(root.glob("entity-*"))]
    palette = np.array([BACKGROUND] + [color(i) for i in range(len(bodies))], np.uint8)
    folder = root / "video"
    folder.mkdir(exist_ok=True)
    for key in ("xyz", "prior"):
        ids = np.stack([raster(o, bodies, i, key) for i in range(25)])
        np.save(root / f"{key}.npy", ids)
        encode(root / ("proxy.mp4" if key == "xyz" else "before.mp4"), palette[ids])
    shutil.copyfile(root / "proxy.mp4", folder / "recording.mp4")
    encode(folder / "cover.png", o["rgb"][0, :1])
    (folder / "prompts.json").write_text(
        json.dumps({"staticPrompt": "", "dynamicPrompts": []})
    )
    (folder / "manifest.csv").write_text(
        "id,proxy_video,first_frame\nslide,recording.mp4,cover.png\n"
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    render(root)
    if "--eden" in sys.argv:
        generate(root)
