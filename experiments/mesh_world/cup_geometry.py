"""Register a Y-up mug to the observed table, rim and protruding handle."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from reconstruct import digest


def circle(points):
    if len(points) < 12:
        raise ValueError("insufficient circular section")
    xy = points[:, :2]
    c = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], (xy**2).sum(1), rcond=None)[0][
        :2
    ]
    return c, np.quantile(np.linalg.norm(xy - c, axis=1), 0.95)


def handle(points, center, radius):
    xy = points[:, :2] - center
    out = xy[np.linalg.norm(xy, axis=1) > 1.16 * radius]
    if len(out) < 5:
        raise ValueError("no handle evidence")
    direction = out.mean(0)
    if np.linalg.norm(direction) < radius:
        raise ValueError("ambiguous handle direction")
    return np.arctan2(direction[1], direction[0])


def register(root):
    import trimesh

    o = np.load(root / "observations.npz")
    sam = np.load(root / "sam.npz")
    if sam["source"] != digest(root / "observations.npz"):
        raise ValueError("wrong clip")
    d = o["depth"]
    y, x = np.indices(d.shape)
    p = o["eye"] + d[..., None] * (
        np.stack([x + 0.5, y + 0.5, np.ones_like(x)], -1)
        @ np.linalg.inv(o["k"]).T
        @ o["camera"]
    )
    mask = sam["mask"][0, 0]
    floor = np.median(p[~mask, 2])
    points = p[mask & (p[..., 2] > floor + 0.005)]
    top = np.quantile(points[:, 2], 0.99)
    center, radius = circle(points[points[:, 2] > top - 0.003])
    yaw = handle(points, center, radius)
    mesh = trimesh.load(root / "low.glb", force="mesh")
    mesh.merge_vertices(merge_norm=True, merge_tex=True)
    if not mesh.is_volume:
        raise ValueError("need a closed mug")
    v = mesh.vertices[:, [0, 2, 1]] * [1, -1, 1]
    v[:, 2] -= v[:, 2].min()
    base = v[v[:, 2] < 0.08 * v[:, 2].max()]
    axis, r = circle(base)
    angle = handle(v, axis, r)
    v[:, :2] -= axis
    v = Rotation.from_euler("z", yaw - angle).apply(v)
    # A robust upper bound on the body radius excludes the handle.
    body_radius = np.quantile(np.linalg.norm(v[:, :2], axis=1), 0.8)
    v[:, :2] *= radius / body_radius
    v[:, 2] *= (top - floor) / v[:, 2].max()
    mesh.vertices = v
    mesh.density = 1 / mesh.volume
    com = mesh.center_mass
    if np.min(np.linalg.eigvalsh(mesh.moment_inertia)) <= 0:
        raise ValueError("invalid mug inertia")
    print(
        "rim",
        center,
        radius,
        "yaw",
        yaw,
        "raw",
        axis,
        r,
        angle,
        "size",
        mesh.extents,
        "COM",
        com,
    )
    np.savez_compressed(
        root / "cup.npz",
        local_vertices=v - com,
        faces=mesh.faces,
        center=np.r_[center, floor] + com,
        inertia=mesh.moment_inertia,
        axis=-com,
        floor=floor,
        yaw=yaw,
        source=digest(root / "observations.npz"),
        sam=digest(root / "sam.npz"),
        low=digest(root / "low.glb"),
        raw=digest(root / "raw.glb"),
    )


def decompose(root):
    import coacd

    b = np.load(root / "cup.npz")
    parts = coacd.run_coacd(
        coacd.Mesh(b["local_vertices"], b["faces"].astype(np.int32)),
        threshold=0.035,
        max_convex_hull=4,
        seed=42,
        decimate=True,
        max_ch_vertex=48,
    )
    if not 2 <= len(parts) <= 4:
        raise ValueError("unexpected part count")
    print("parts", [len(p[0]) for p in parts])
    np.savez_compressed(
        root / "parts.npz", *[p[0] for p in parts], source=digest(root / "cup.npz")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["register", "decompose"])
    p.add_argument("root", type=Path)
    a = p.parse_args()
    (register if a.stage == "register" else decompose)(a.root)
