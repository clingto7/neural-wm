"""Audit the fixed-camera default demo against the reference and the proxy."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation, Slerp

from palette import BACKGROUND, color
from stream_movie import font
from studio import Asset
from video import encode, frame


def read(path, proxy=False):
    cmd = ["ffmpeg", "-loglevel", "error", "-i", str(path)]
    if proxy:
        cmd += ["-vf", "format=rgb24,crop=512:307:0:6,scale=640:384:flags=bilinear"]
    raw = subprocess.check_output([*cmd, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    return np.frombuffer(raw, np.uint8).reshape(25, 384, 640, 3)


def center(rgb, proxy=False):
    r, g, b = rgb.astype(float).transpose(3, 0, 1, 2)
    mask = (
        (g - r > 60) & (b - r > 45) if proxy else (b - r > 35) & (b - g > 8) & (b > 65)
    )
    if np.min(mask.sum((1, 2))) < 100:
        raise ValueError("unreliable color mask")
    return np.stack([np.argwhere(m).mean(0) for m in mask])


def check(root):
    asset = Asset(root, "puck")
    result = asset.trial()
    folder = asset.out / result["key"]
    assert (folder / "generation.json").exists()
    asset.render(result)
    video = folder / "video"
    meta = json.loads((video / "source.json").read_text())
    assert all(meta[k] == v for k, v in result["info"].items())
    rgb = np.load(asset.folder / "observations.npz")["rgb"][1]
    obs = rgb[np.rint(np.arange(25) * 30 / 24).astype(int)]
    proxy = read(folder / "proxy.mp4", True)
    eden = read(folder / "eden.mp4")
    b = asset.b
    q = np.array(result["before"])
    u = np.arange(25) / 24
    t = np.arange(31) / 30
    rot = Slerp(t, Rotation.from_quat(q[:, [4, 5, 6, 3]]))(u).as_matrix()
    xyz = np.column_stack([np.interp(u, t, col) for col in q[:, :3].T])
    points = b["local_vertices"] @ rot.transpose(0, 2, 1) + xyz[:, None, :]
    prior = np.stack(
        [
            np.where(
                frame(p, b["faces"], b["floor"])[1][..., None],
                color(0),
                np.array(BACKGROUND, np.uint8),
            )
            for p in points
        ]
    )
    encode(folder / "before.mp4", prior)
    prior = read(folder / "before.mp4", True)
    obs = np.stack(
        [
            np.asarray(
                Image.fromarray(arr)
                .resize((512, 320))
                .crop((0, 6, 512, 313))
                .resize((640, 384))
            )
            for arr in obs
        ]
    )
    frames = []
    for j in range(25):
        canvas = Image.new("RGB", (1220, 726), "#102830")
        draw = ImageDraw.Draw(canvas)
        draw.text((25, 19), "圆盘  /  水平冲量 0.74 N·s", fill="#e1f3eb", font=font(29))
        draw.text(
            (934, 25), f"慢放  × 0.25     {j / 24:.2f} s", fill="#8dd9c7", font=font(21)
        )
        for k, (title, v) in enumerate(
            zip(
                ("参考视频", "初始物性", "校准后 · 物理代理", "EdenLive · 视频输出"),
                (obs, prior, proxy, eden),
                strict=True,
            )
        ):
            x, y = 24 + k % 2 * 596, 76 + k // 2 * 321
            draw.text((x, y), title, font=font(21), fill="#faf7ec")
            canvas.paste(
                Image.fromarray(v[j]).crop((124, 103, 508, 279)).resize((576, 264)),
                (x, y + 36),
            )
        frames.append(np.asarray(canvas))
    encode(folder / "comparison.mp4", np.stack(frames), 6)
    imgs = [Image.fromarray(arr).resize((854, 508)) for arr in frames]
    imgs[0].save(
        folder / "comparison.gif",
        save_all=True,
        append_images=imgs[1:],
        loop=0,
        duration=[160] * 24 + [1000],
    )
    imgs[-1].save(folder / "last.png")
    stats = {}
    for title, a, b in [
        ("initial_ref", prior, obs),
        ("proxy_ref", proxy, obs),
        ("eden_proxy", eden, proxy),
        ("eden_ref", eden, obs),
    ]:
        err = np.linalg.norm(
            center(a, a is prior or a is proxy) - center(b, b is proxy), axis=1
        )
        stats[title] = [err.mean(), err.max(), err[-1]]
    print(stats)
    (folder / "metrics.json").write_text(json.dumps(stats))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
