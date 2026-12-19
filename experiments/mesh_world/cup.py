"""Fixed visual mesh and mass properties, alternative mug contact surfaces."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import ConvexHull

from cone import guarded
from fit import fit
from geometry import rectangle
from matrix import Raster
from reconstruct import digest
from world import ACTIONS, HZ, INITIAL, compile_rollout

GROUPS = ("C1", "C2", "C3", "C4")
TESTS = {k: (v, 0.0) for k, v in ACTIONS.items() if k != "train"}
for action in ("side", "diagonal"):
    for sign in (-1, 1):
        TESTS[f"{action}_{sign}"] = (ACTIONS[action], sign * 0.02)


def load(root):
    b = dict(np.load(root / "cup.npz"))
    parts = dict(np.load(root / "parts.npz"))
    for key, name in [
        ("source", "observations.npz"),
        ("sam", "sam.npz"),
        ("low", "low.glb"),
        ("raw", "raw.glb"),
    ]:
        if digest(root / name) != b[key]:
            raise ValueError(name)
    if parts.pop("source") != digest(root / "cup.npz"):
        raise ValueError("decomposition mismatch")
    b["parts"] = list(parts.values())
    return b


def shapes(b, group):
    v = b["local_vertices"]
    bottom = v[:, 2].min()
    h = np.ptp(v[:, 2]) / 2
    if group == "C1":
        basis = rectangle(v[:, :2])
        xy = v[:, :2] @ basis.T
        center = (xy.min(0) + xy.max(0)) / 2 @ basis
        return [
            (
                "box",
                np.r_[center, bottom + h],
                np.r_[np.ptp(xy, axis=0) / 2, h],
                np.arctan2(*basis[0, ::-1]),
            )
        ]
    if group == "C2":
        axis = b["axis"][:2]
        radius = np.quantile(np.linalg.norm(v[:, :2] - axis, axis=1), 0.8)
        return [("cylinder", np.r_[axis, bottom + h], np.array([radius, h]), 0.0)]
    if group not in ("C3", "C4"):
        raise ValueError(group)
    pieces = [v[ConvexHull(v).vertices]] if group == "C3" else b["parts"]
    # Preserve the common resting height after hull simplification.
    shift = bottom - min(piece[:, 2].min() for piece in pieces)
    return [("mesh", np.array([0, 0, shift]), piece, 0.0) for piece in pieces]


def xml(b, group):
    def vec(a):
        return " ".join(map(str, np.ravel(a)))

    mesh = []
    geoms = []
    pairs = []
    for i, (kind, center, size, yaw) in enumerate(shapes(b, group)):
        if kind == "mesh":
            mesh.append(f'<mesh name="m{i}" vertex="{vec(size)}"/>')
            attr = f'mesh="m{i}"'
        else:
            attr = f'size="{vec(size)}"'
        geoms.append(
            f'<geom name="g{i}" type="{kind}" {attr} pos="{vec(center)}" euler="0 0 {yaw}"/>'
        )
        pairs.append(
            f'<pair geom1="floor" geom2="g{i}" friction=".25 .25" condim="3"/>'
        )
    I = b["inertia"]
    inertia = vec([*I.diagonal(), I[0, 1], I[0, 2], I[1, 2]])
    return f"""<mujoco><compiler angle="radian" inertiafromgeom="false"/>
    <option timestep="{1 / HZ}" iterations="8" cone="elliptic" solver="Newton"/>
    <asset>{"".join(mesh)}</asset>
    <worldbody><geom name="floor" pos="0 0 {float(b["floor"])}" type="plane" size="2 2 .1"/>
    <body pos="{vec(b["center"])}"><freejoint/>
    <inertial pos="0 0 0" mass="1" fullinertia="{inertia}"/>
    {"".join(geoms)}</body></worldbody>
    <contact>{"".join(pairs)}</contact></mujoco>"""


def simulator(b, group):
    run = guarded(compile_rollout(xml(b, group)))

    def sim(mu, action, grad=False, *, offset=0.0):
        impulse = np.r_[action, 0.0]
        angular = np.linalg.solve(
            b["inertia"], [0.0, 0.0, offset * np.linalg.norm(action)]
        )
        return run(mu, np.r_[impulse, angular], grad)

    return sim


def source(root):
    return {f: digest(root / f) for f in ("cup.npz", "parts.npz", "sam.npz")}


def train(root, group):
    b = load(root)
    sim = simulator(b, group)
    render = Raster(b)
    sam = np.load(root / "sam.npz")
    if sam["source"] != b["source"]:
        raise ValueError("SAM source mismatch")
    start_time = perf_counter()
    for mu in INITIAL:
        q, j = sim(mu, ACTIONS["train"], True)
        if not np.isfinite(j).all():
            raise FloatingPointError("invalid contact gradient")
        np.testing.assert_allclose(q, sim(mu, ACTIONS["train"]), atol=1e-6, rtol=0)
        print(group, mu, q[-1], np.linalg.norm(j))
    warm = perf_counter() - start_time
    rows = []
    for i, arr in enumerate(sam["mask"]):
        mask = torch.tensor(arr, dtype=torch.float64)
        for start in INITIAL:
            t = perf_counter()
            result = fit(sim, mask, "joint", start, render)
            print(i, start, result["mu"], result["status"])
            rows.append(dict(clip=i, start=start, seconds=perf_counter() - t, **result))
    (root / f"{group}.json").write_text(
        json.dumps(
            {"group": group, "source": source(root), "warm": warm, "rows": rows},
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=GROUPS)
    args = p.parse_args()
    train(args.root, args.group)
