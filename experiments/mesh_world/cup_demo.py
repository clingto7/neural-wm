"""Interactive mug release with a signed, perpendicular impulse lever arm."""

import json
from functools import lru_cache

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from cup import GROUPS, load, shapes, simulator, source
from cup_reference import oracle
from cup_score import relative, rotations
from reconstruct import digest
from world import INITIAL, MATERIALS


def proxy(b, g):
    pieces = []
    for kind, center, size, yaw in shapes(b, g):
        if kind == "box":
            part = trimesh.creation.box(extents=2 * size)
        elif kind == "cylinder":
            part = trimesh.creation.cylinder(radius=size[0], height=2 * size[1])
        else:
            part = trimesh.convex.convex_hull(size)
        part.vertices = Rotation.from_euler("z", yaw).apply(part.vertices) + center
        pieces.append(part)
    mesh = trimesh.util.concatenate(pieces)
    return [mesh.vertices.round(6).tolist(), mesh.faces.tolist()]


def trials(root):
    b = load(root)
    ref = np.load(root / "reference.npz")
    fits = {}
    for g in GROUPS:
        d = json.loads((root / f"{g}-scores.json").read_text())
        if d["source"] != source(root) or d["fit_hash"] != digest(root / f"{g}.json"):
            raise ValueError("outdated scores")
        fits[g] = d["rows"]

    @lru_cache(maxsize=4)
    def model(g):
        return simulator(b, g), proxy(b, g)

    def trial(args):
        group = args["group"][0]
        mu, start, speed, theta, arm = [
            float(args[k][0]) for k in ("mu", "start", "speed", "angle", "arm")
        ]
        if not (
            group in GROUPS
            and mu in MATERIALS
            and start in INITIAL
            and 0 <= speed <= 1.2
            and 0 <= theta <= 360
            and -3 <= arm <= 3
        ):
            raise ValueError()
        (fit,) = [
            r
            for r in fits[group]
            if r["start"] == start and r["clip"] == MATERIALS.index(mu)
        ]
        sim, collision = model(group)
        t = np.deg2rad(theta)
        v = speed * np.array([np.cos(t), np.sin(t)])
        reference = oracle(mu, v, arm / 100)
        rows = []
        for i, m in enumerate([mu, start, fit["mu"]]):
            q = sim(m, v, offset=arm / 100) if i else reference
            mesh, faces = (
                (b["local_vertices"], b["faces"])
                if i
                else (ref["vertices"], ref["faces"])
            )
            rows.append(
                {
                    "mu": m,
                    "points": mesh.round(6).tolist(),
                    "faces": faces.tolist(),
                    "collision": collision if i else None,
                    "rotation": rotations(q).as_matrix().tolist(),
                    "xyz": q[:, :3].tolist(),
                    "err": (
                        100 * np.linalg.norm(q[:, :3] - reference[:, :3], axis=1)
                    ).tolist(),
                    "angle": np.rad2deg(
                        (relative(q) * relative(reference).inv()).magnitude()
                    ).tolist(),
                }
            )
        spin = [t for k, t in fit["fit"].items() if "_" in k]
        rows[-1].update(
            history=fit["history"],
            status=fit["status"],
            geometry=f"自动配准 · {len(b['faces'])} 面 · 把手方位 {np.degrees(b['yaw']):.1f}°",
            spin=[float(np.mean([t[k] for t in spin])) for k in ("cm", "deg")],
        )
        return json.dumps(rows, allow_nan=False).encode()

    return fits, trial
