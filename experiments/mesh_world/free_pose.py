"""Initial RGB-D pose without a support anchor. No trajectory inputs."""

import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from instances import cloud
from reconstruct import digest


def register(root, path):
    obs = np.load(root / "observations.npz")
    track = np.load(path / "sam.npz")
    assert track["source"] == digest(root / "observations.npz")
    n, d = track["normal"], track["d"]
    mask = track["mask"][0, 0]
    pts = cloud(obs)[mask]
    pts = pts[np.abs(pts @ n - d) > 0.003]
    pix = np.argwhere(mask)[:, ::-1] + 0.5
    k, cam, eye = obs["k"], obs["camera"], obs["eye"]
    mesh = trimesh.load(path / "low.glb", force="mesh")
    mesh.merge_vertices(merge_norm=True, merge_tex=True)
    v = mesh.vertices - mesh.convex_hull.center_mass
    origin = (v.min(0) + v.max(0)) / 2
    v -= origin
    ang = np.arange(48) * np.pi / 24
    rays = np.array([np.cos(ang), np.sin(ang)])
    target = (pix @ rays).max(0) + 0.5
    tree = cKDTree(
        trimesh.sample.sample_surface(mesh, 12000, seed=5)[0]
        - mesh.convex_hull.center_mass
        - origin
    )
    z = np.median(obs["depth"][mask])
    factor = z / k[0, 0]
    center = np.r_[(pix.min(0) + pix.max(0)) / 2, 1.0] @ np.linalg.inv(k).T

    def transform(p):
        r = Rotation.from_rotvec(p[:3]).as_matrix()
        t = eye + (center * (z + p[5]) + np.r_[p[3:5], 0.0]) @ cam
        return r, t, np.exp(p[6])

    def error(p, stride):
        r, t, s = transform(p)
        q = (v @ r.T * s + t - eye) @ cam.T @ k.T
        outline = ((q[:, :2] / q[:, 2:]) @ rays).max(0) - target
        depth = tree.query(((pts[::stride] - t) @ r) / s)[0] * s
        return np.r_[outline, depth / factor * np.sqrt(len(ang) / len(depth))]

    candidates = []
    for rot in Rotation.random(512, random_state=8):
        extent = np.ptp(rot.apply(v) @ cam.T, axis=0)
        s = factor * np.linalg.norm(np.ptp(pix, axis=0)) / np.linalg.norm(extent[:2])
        p = np.r_[rot.as_rotvec(), 0, 0, extent[2] * s * 0.35, np.log(s)]
        candidates.append((np.linalg.norm(error(p, 75)), p))
    fits = [
        least_squares(error, p, args=(max(1, len(pts) // 500),), max_nfev=40)
        for _, p in sorted(candidates, key=lambda item: item[0])[:10]
    ]
    opt = min(fits, key=lambda item: item.cost)
    r, t, s = transform(opt.x)
    vertices = v @ r.T * s + t
    gap = (vertices @ n).min() - d
    np.savez(
        path / "body.npz",
        xyz=vertices,
        faces=mesh.faces,
        normal=n,
        d=d,
        source=digest(path / "sam.npz"),
        mesh=digest(path / "low.glb"),
    )
    print(path.name, "gap", gap, "extents", np.ptp(vertices, axis=0), "cost", opt.cost)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for path in sorted(root.glob("entity-*")):
        register(root, path)
