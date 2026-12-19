"""Visualize frozen g1 replays on the Mac. No simulation or parameter selection."""

import glob
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.spatial.transform import Rotation

FONT = glob.glob(
    "/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*/AssetData/PingFang.ttc"
)[0]
GOLD = "#ffbb47"
PALE = "#f4f7fa"
CYAN = "#49ded3"
WIDTH, HEIGHT = 1560, 962
BOX = (48, 31, 192, 121)


@lru_cache
def font(size):
    return ImageFont.truetype(FONT, size)


def load(f, g):
    obs = dict(np.load(f / "observations.npz"))
    data = dict(np.load(g / "replay.npz"))
    mesh = dict(np.load(f / "cup.npz"))
    data["mask"] = np.unpackbits(data["masks"], axis=-1).astype(bool)
    data["labels"] = np.load(f / "labels.npy")
    return {**obs, **data, **mesh}


def proxy(b, i, a, t, ref):
    pose = b["poses"][i, a, t]
    world = Rotation.from_quat(pose[[4, 5, 6, 3]]).apply(b["local_vertices"]) + pose[:3]
    q = (world - b["eye"]) @ b["camera"].T @ b["k"].T
    uv = (q[:, :2] / q[:, 2:] - BOX[:2]) * (384 / (BOX[2] - BOX[0]))
    faces = b["faces"]
    tri = world[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-10)
    light = np.clip(normals @ [-0.3, -0.48, 0.82], 0, 1)
    colors = (
        (np.array([46, 207, 198]) * (0.52 + 0.48 * light[:, None])).astype(int).tolist()
    )
    canvas = Image.new("RGB", (384, 240), "#172b39")
    draw = ImageDraw.Draw(canvas)
    for x in range(0, 385, 48):
        draw.line((x, 0, x, 240), fill="#1d3443")
    for y in range(24, 240, 48):
        draw.line((0, y, 384, y), fill="#1d3443")
    points = uv[faces].reshape(-1, 6).tolist()
    for j in np.argsort(q[faces, 2].mean(1))[::-1]:
        draw.polygon(points[j], fill=tuple(colors[j]))
    mask = (
        Image.fromarray(ref.astype("uint8") * 255)
        .crop(BOX)
        .resize((384, 240), Image.Resampling.BILINEAR)
    )
    edge = np.asarray(mask.filter(ImageFilter.MaxFilter(5))) - np.asarray(
        mask.filter(ImageFilter.MinFilter(3))
    )
    canvas.paste(GOLD, (0, 0, 384, 240), Image.fromarray(edge))
    return canvas.resize((360, 225), Image.Resampling.LANCZOS)


def frame(items, scene, a, t, retention=False):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#091924")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, s, size=22, color=PALE):
        draw.text((x, y), s, font=font(size), fill=color, anchor="lm")

    action = ("自由滑动", "定量推动", "偏心推动", "撞击挡板")[a]
    label(
        32,
        44,
        "学完后重放  /  " + action if retention else "逐段学习  /  " + action,
        34,
    )
    label(685, 44, "参考轮廓", 23, GOLD)
    label(823, 44, "模拟网格", 23, CYAN)
    label(1105, 44, f"物性组 {scene + 1}     动作 {a + 1} / 4     {t / 30:.2f} s", 22)
    cols = (32, 412, 792, 1172)
    for x, title in zip(
        cols,
        ["参考视频", "刚学完滑动", "四段后 · 无历史约束", "四段后 · 有历史约束"]
        if retention
        else ["参考视频", "学习前", "只学过自由滑动", "学完四段视频"],
        strict=True,
    ):
        label(x, 106, title, 24)
    clip = 4 * scene + a
    for row, (name, b) in enumerate(items):
        y = 137 + row * 253
        ref = b["labels"][clip, t]
        rgb = (
            Image.fromarray(b["rgb"][clip, t])
            .crop(BOX)
            .resize((360, 225), Image.Resampling.LANCZOS)
        )
        canvas.paste(rgb, (cols[0], y))
        draw.rounded_rectangle((40, y + 8, 137, y + 43), radius=6, fill="#142634")
        label(51, y + 26, name, 20)
        choices = ((1, 1), (4, 0), (4, 1)) if retention else ((0, 1), (1, 1), (4, 1))
        for col, (step, method) in enumerate(choices, 1):
            idx = b["index"][scene * 2, step, method]
            canvas.paste(proxy(b, idx, a, t, ref), (cols[col], y))
            pred = b["mask"][idx, a, t]
            iou = np.sum(pred & ref) / np.sum(pred | ref)
            label(cols[col] + 12, y + 20, f"IoU  {iou:.0%}", 18)
    label(
        32,
        927,
        ("旧动作保持测试" if retention else "单估计 + 历史约束")
        + "    /    同一相机，等比例裁切    /    逐帧 IoU 使用原始分辨率    /    1⁄3 倍速，末帧停留",
        21,
        "#b7c8d1",
    )
    return canvas


def main(f, g):
    items = [
        (title, load(f / key, g / key))
        for title, key in [("圆盘", "puck"), ("斜楔", "wedge"), ("方台体", "taper")]
    ]
    frames = [
        frame(items, 1, 0, t, True).resize((1040, 641), Image.Resampling.LANCZOS)
        for t in range(31)
    ]
    frames[-1].save(g / "retention.png")
    frames[0].save(
        g / "retention.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[100] * 30 + [1400],
        loop=0,
    )
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        "10",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        str(g / "learning.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as video:
        for i in range(2):
            for a in range(4):
                for t in range(31):
                    img = frame(items, i, a, t)
                    if t == 30:
                        img.save(g / f"frame-{i}-{a}.png")
                    video.stdin.write(img.tobytes() * (10 if t == 30 else 1))
        video.stdin.close()
        assert video.wait() == 0


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
