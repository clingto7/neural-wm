"""Offline-only metrics and video. Labels never enter segmentation or dynamics."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from reconstruct import digest
from stream_movie import font
from studio_check import read
from video import encode


def iou(a, b):
    return float(np.mean((a & b).sum((-2, -1)) / (a | b).sum((-2, -1))))


def score(root):
    truth = np.load(root / "truth.npz")
    labels = truth["labels"]
    entities = sorted(root.glob("entity-*"))
    sam = np.stack([np.load(p / "sam.npz")["mask"][0] for p in entities])
    ids = np.unique(labels[labels > 0])
    costs = [[iou(m[0], labels[0] == k) for k in ids] for m in sam]
    rows, cols = linear_sum_assignment(costs, maximize=True)
    assert len(rows) == len(ids) == len(entities)
    frames = np.rint(np.arange(25) * 30 / 24).astype(int)
    scores = []
    for i, j in zip(rows, cols, strict=True):
        target = labels == ids[j]
        b = np.load(entities[i] / "body.npz")
        n = b["normal"]
        assert np.isclose(np.linalg.norm(n), 1)
        poses = np.load(entities[i] / "poses.npz")["xyz"]
        assert np.isfinite(poses).all()
        assert (poses @ n - b["d"]).min() > -1e-6
        obj = {
            "id": int(ids[j]),
            "sam": iou(sam[i], target),
            "normal_error_deg": float(
                np.rad2deg(np.arccos(np.clip(n @ truth["normal"], -1, 1)))
            ),
        }
        for key in ("prior", "xyz"):
            obj[key] = iou(np.load(root / f"{key}.npy") == i + 1, target[frames])
        scores.append(obj)
    print(scores)
    (root / "scores.json").write_text(json.dumps(scores))
    inputs = json.loads((root / "video/prompts.json").read_text())
    assert inputs == {"staticPrompt": "", "dynamicPrompts": []}
    result = json.loads((root / "generation.json").read_text())
    assert (
        digest(root / "proxy.mp4") == result["proxy"]
        and digest(root / "eden.mp4") == result["output"]
    )
    ref = np.load(root / "observations.npz")["rgb"][0, frames]
    vids = [
        ref,
        np.load(root / "prior.npy"),
        np.load(root / "xyz.npy"),
        read(root / "eden.mp4"),
    ]
    from palette import BACKGROUND, color

    pal = np.array([BACKGROUND] + [color(i) for i in range(len(entities))], np.uint8)
    ims = []
    for t in range(25):
        im = Image.new("RGB", (1072, 754), "#102830")
        pen = ImageDraw.Draw(im)
        for k, title in enumerate(
            ("合成参考", "校准前", "校准后 · 实体色块", "EdenLive · 空提示词")
        ):
            x, y = 16 + 528 * (k % 2), 10 + 372 * (k // 2)
            v = vids[k][t]
            if k in [1, 2]:
                v = pal[v]
            img = Image.fromarray(v)
            if k != 3:
                img = img.crop((0, 6, 512, 313))
            im.paste(img.resize((512, 308)), (x, y + 43))
            pen.text((x, y), title, font=font(24), fill="#f1f7f5")
            pen.text((x + 420, y + 2), f"{t / 24:.2f} s", font=font(21), fill="#89d6cf")
        ims.append(im)
    encode(root / "compare.mp4", np.stack(ims), 8)
    thumbs = [im.resize((804, 566)) for im in ims]
    thumbs[0].save(
        root / "compare.gif",
        save_all=True,
        append_images=thumbs[1:],
        duration=[120] * 24 + [850],
        loop=0,
    )
    for i in (0, 5, 9, 24):
        thumbs[i].save(root / f"view{i}.png")


if __name__ == "__main__":
    score(Path(sys.argv[1]))
