"""Offline proxy and observed RGB clips. Never feed generated pixels into calibration."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from matrix import body, engine
from palette import BACKGROUND
from palette import color as entity_color
from reconstruct import digest
from world import ACTIONS, CAM, EYE, FPS, F, H, N, W


def encode(path, rgb, fps=24):
    h, w = rgb.shape[1:3]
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
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
    ]
    if path.suffix == ".mp4":
        cmd += [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "15",
            "-movflags",
            "+faststart",
        ]
    else:
        cmd += ["-frames:v", "1"]
    subprocess.run([*cmd, str(path)], input=rgb.astype(np.uint8).tobytes(), check=True)


def observed(root):
    rgb = np.load(root / "observations.npz")["rgb"]
    mask = np.load(root / "sam.npz")["mask"]
    tracks = np.concatenate([rgb, mask[..., None] * np.uint8([36, 196, 171])], axis=3)
    encode(root / "observed.mp4", np.concatenate(tracks, axis=1), FPS)


def frame(points, faces, floor, *, cup=False):
    # All triangles in this tabletop setup are in front of the camera.
    h, w = H * 2, W * 2
    cam = (points - EYE) @ CAM.T
    if np.min(cam[:, 2]) <= 0:
        raise ValueError("object behind camera")
    uv = 2 * F * cam[:, :2] / cam[:, 2:] + [w / 2, h / 2]
    y, x = np.mgrid[:h, :w]
    rays = (
        np.stack(
            [(x + 0.5 - w / 2) / (2 * F), (y + 0.5 - h / 2) / (2 * F), np.ones_like(x)],
            -1,
        )
        @ CAM
    )
    depth = (floor - EYE[2]) / rays[:, :, 2]
    rgb = np.full((h, w, 3), [206, 191, 172], np.uint8)
    mask = np.zeros((h, w), bool)
    for tri in faces:
        p = uv[tri]
        x0, y0 = np.maximum(0, np.floor(p.min(0)).astype(int))
        x1, y1 = np.minimum([w, h], np.ceil(p.max(0)).astype(int))
        mat = np.column_stack((p, np.ones(3)))
        if x1 <= x0 or y1 <= y0 or abs(np.linalg.det(mat)) < 1e-8:
            continue
        r = np.s_[y0:y1, x0:x1]
        weights = np.stack(
            [x[r] + 0.5, y[r] + 0.5, np.ones_like(x[r])], -1
        ) @ np.linalg.inv(mat)
        z = 1 / np.maximum(weights @ (1 / cam[tri, 2]), 1.0e-9)
        valid = (weights.min(-1) >= -1.0e-8) & (z < depth[r])
        depth[r][valid] = z[valid]
        mask[r][valid] = True
        a, b, c = points[tri]
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)
        if normal @ (EYE - a) < 0:
            normal *= -1
        color = np.array([244, 171, 83] if normal[2] > 0.65 else [49, 137, 156])
        if cup:
            color = np.array([43, 134, 182])
        rgb[r][valid] = np.clip(
            color * (0.82 + 0.2 * normal @ [-0.4, -0.4, 0.8]), 0, 255
        )
    if not mask.any():
        raise ValueError("invisible proxy")
    return rgb, mask, depth.astype(np.float32)


def recording(root, group, backend):
    b = body(root, group)
    scores = root / f"{group}-{backend}-scores.json"
    data = json.loads(scores.read_text())
    if group.startswith("B") and data["geometry"] != digest(root / "body.npz"):
        raise ValueError("stale geometry")
    row = next(
        r for r in data["rows"][0] if r["method"] == "joint" and r["start"] == 0.11
    )
    q = engine(b)(row["mu"], ACTIONS["fast"])
    write_clip(
        root,
        b,
        q,
        {
            "group": group,
            "backend": backend,
            "mu": row["mu"],
            "action": ACTIONS["fast"],
            "fit": digest(scores),
            "geometry": data["geometry"],
        },
    )


def mug(root):
    from cup import TESTS, load, simulator, source

    b = load(root)
    scores = root / "C3.json"
    data = json.loads(scores.read_text())
    if data["source"] != source(root):
        raise ValueError("stale cup fit")
    (row,) = [r for r in data["rows"] if r["clip"] == 0 and r["start"] == 0.42]
    v, offset = TESTS["diagonal_1"]
    q = simulator(b, "C3")(row["mu"], v, offset=offset)
    write_clip(
        root,
        b,
        q,
        {
            "group": "C3",
            "backend": "cuda",
            "mu": row["mu"],
            "action": v,
            "offset_m": offset,
            "fit": digest(scores),
            "geometry": digest(root / "cup.npz"),
        },
        cup=True,
    )


def write_clip(root, b, q, metadata, *, cup=False, observations=None, prompt=None):
    t = np.arange(N) / FPS
    target = np.arange(25) / 24
    rot = Slerp(t, Rotation.from_quat(q[:, [4, 5, 6, 3]]))(target)
    xyz = np.column_stack([np.interp(target, t, col) for col in q[:, :3].T])
    pts = b["local_vertices"] @ rot.as_matrix().transpose(0, 2, 1) + xyz[:, None, :]
    rgb, mask, depth = map(
        np.stack, zip(*(frame(p, b["faces"], b["floor"], cup=cup) for p in pts))
    )
    out = root / "video"
    out.mkdir(exist_ok=True)
    if prompt is not None:
        rgb = np.where(mask[..., None], entity_color(0), np.array(BACKGROUND, np.uint8))
    encode(out / "recording.mp4", rgb)
    encode(
        out / "cover.png",
        np.load(observations or root / "observations.npz")["rgb"][0, :1],
    )
    (root / "proxy.mp4").write_bytes((out / "recording.mp4").read_bytes())
    np.savez_compressed(out / "geometry.npz", mask=mask, depth=depth, t=target, xyz=xyz)
    (out / "prompts.json").write_text(
        json.dumps(
            {
                "staticPrompt": prompt
                if prompt is not None
                else (
                    "Fixed camera. A blue ceramic mug with a handle slides and rotates upright on a plain light wooden tabletop, slows down and stops."
                    if cup
                    else "Fixed camera. An orange and teal rectangular cardboard box slides on a plain light wooden tabletop, slows down and stops."
                ),
                "dynamicPrompts": [],
            }
        )
    )
    (out / "manifest.csv").write_text(
        "id,proxy_video,first_frame\nslide,recording.mp4,cover.png\n"
    )
    (out / "source.json").write_text(
        json.dumps(
            {
                **metadata,
                "fps": 24,
                "frames": 25,
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--group", choices=["A1", "A2", "B1", "B2"], default="B2")
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--cup", action="store_true")
    args = p.parse_args()
    observed(args.root)
    if args.cup:
        mug(args.root)
    else:
        recording(args.root, args.group, args.backend)
