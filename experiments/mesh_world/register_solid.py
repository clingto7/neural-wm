"""Category-independent support search using only the initial mask, depth and mesh."""

import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from reconstruct import digest


def register(root):
    o = np.load(root / "observations.npz")
    sam = np.load(root / "sam.npz")
    assert sam["source"] == digest(root / "observations.npz")
    mask = sam["mask"][0, 0]
    depth = o["depth"]
    y, x = np.indices(depth.shape)
    pixel = np.stack([x + 0.5, y + 0.5, np.ones_like(x)], -1)
    k, cam, eye = o["k"], o["camera"], o["eye"]
    cloud = eye + depth[..., None] * (pixel @ np.linalg.inv(k).T @ cam)
    floor = np.median(cloud[~mask, 2])
    points = cloud[mask & (cloud[..., 2] > floor + 0.003)]
    uv = pixel[mask, :2]
    angles = np.arange(32) * np.pi / 16
    rays = np.array([np.cos(angles), np.sin(angles)])
    target = (uv @ rays).max(0) + 0.5
    mesh = trimesh.load(root / "low.glb", force="mesh")
    mesh.merge_vertices(merge_norm=True, merge_tex=True)
    hull = mesh.convex_hull
    v = hull.vertices - hull.center_mass
    # Candidate bases are high-area hull facets, without an assumed up axis.
    normals = []
    for n in hull.face_normals[np.argsort(-hull.area_faces)]:
        if all(n @ m < 0.975 for m in normals):
            normals.append(n)
        if len(normals) == 16:
            break
    depth_scale = np.median(depth[mask]) / k[0, 0]
    extent = np.linalg.norm(np.ptp(uv, axis=0)) * depth_scale
    scale = extent / np.linalg.norm(np.ptp(v, axis=0))
    tree = cKDTree(
        np.vstack(
            [
                v,
                hull.triangles_center - hull.center_mass,
                trimesh.sample.sample_surface(hull, 3500, seed=13)[0]
                - hull.center_mass,
            ]
        )
    )
    center = np.median(points[:, :2], axis=0)

    def transform(param, R):
        yaw, dx, dy, size = param
        rot = Rotation.from_euler("z", yaw).as_matrix() @ R
        s = scale * np.exp(size)
        t = np.r_[center + [dx, dy], floor - (v @ rot[2]).min() * s]
        return rot, s, t

    def error(param, R, full=True):
        rot, s, t = transform(param, R)
        q = ((v @ rot.T * s + t - eye) @ cam.T) @ k.T
        outline = ((q[:, :2] / q[:, 2:]) @ rays).max(0) - target
        dist = tree.query(((points if full else points[::12]) - t) @ rot / s)[0] * s
        return np.r_[outline, dist / depth_scale * np.sqrt(len(rays) / len(dist))]

    candidates = []
    for n in normals:
        R = trimesh.geometry.align_vectors(n, [0, 0, -1])[:3, :3]
        for a in np.arange(24) * np.pi / 12:
            p = np.array([a, 0, 0, 0])
            candidates.append((np.linalg.norm(error(p, R, False)), p, R))
    fits = []
    for _, p, R in sorted(candidates, key=lambda c: c[0])[:12]:
        opt = least_squares(error, p, args=(R,), max_nfev=32)
        fits.append((opt.cost, transform(opt.x, R)))
    cost, (rot, s, t) = min(fits, key=lambda c: c[0])
    hull.density = 1 / hull.volume
    inertia = rot @ hull.moment_inertia @ rot.T * s**2
    vertices = (mesh.vertices - hull.center_mass) @ rot.T * s
    assert np.isclose(vertices[:, 2].min() + t[2], floor)
    np.savez(
        root / "cup.npz",
        local_vertices=vertices,
        faces=mesh.faces,
        center=t,
        inertia=inertia,
        floor=floor,
        source=digest(root / "observations.npz"),
        sam=digest(root / "sam.npz"),
        low=digest(root / "low.glb"),
    )
    print(root.name, len(mesh.faces), cost, t, np.ptp(vertices, axis=0))


if __name__ == "__main__":
    register(Path(sys.argv[1]))
