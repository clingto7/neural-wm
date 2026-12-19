"""Numerical system identification on a frozen mesh. No oracle dependencies."""

import hashlib
import json
from dataclasses import asdict

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from interventions import TRAIN
from reconstruct import digest
from world import FPS, HZ, N

NAMES = (
    "friction",
    "kg",
    "inertia_ratio",
    "width_ratio",
    "com_x",
    "com_y",
    "hull_x",
    "hull_y",
)
BASE = np.array([0.25, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
SCALE = np.array([0.12, 0.35, 0.4, 0.15, 0.008, 0.008, 0.008, 0.008])
LO = np.array([0.07, 0.55, 0.5, 0.75, -0.015, -0.015, -0.015, -0.015])
HI = np.array([0.5, 1.6, 1.8, 1.25, 0.015, 0.015, 0.015, 0.015])
STARTS = (0.12, 0.41)


def sources(root):
    hashes = {f: digest(root / f) for f in ("cup.npz", "observations.npz", "sam.npz")}
    hashes["controls"] = hashlib.sha256(
        json.dumps(list(map(asdict, TRAIN)), sort_keys=True).encode()
    ).hexdigest()
    return hashes


def vec(x):
    return " ".join(map(str, np.ravel(x)))


class World:
    def __init__(self, b):
        self.b = b
        v = b["local_vertices"]
        self.hull = v[ConvexHull(v).vertices]

    def model(self, x):
        mu, mass, inertia, width, cx, cy, hx, hy = x
        com = np.array([cx, cy, 0.0])
        # Body frame is centered at the current COM. Visual frame never moves on reset.
        points = self.hull * [width, width, 1] + [hx, hy, 0] - com
        tensor = self.b["inertia"] * mass * inertia
        principal = vec([*tensor.diagonal(), tensor[0, 1], tensor[0, 2], tensor[1, 2]])
        xml = f"""<mujoco><compiler inertiafromgeom="false"/>
        <option timestep="{1 / HZ}" solver="Newton" cone="elliptic" iterations="8"/>
        <asset><mesh name="hull" vertex="{vec(points)}"/></asset>
        <worldbody>
        <geom name="table" type="plane" size="2 2 .1" pos="0 0 {float(self.b["floor"])}"/>
        <geom name="wall" type="plane" size="2 2 .1" zaxis="0 -1 0" pos="0 5 0"/>
        <body pos="{vec(self.b["center"] + com)}"><freejoint/>
        <inertial mass="{mass}" pos="0 0 0" fullinertia="{principal}"/>
        <geom name="body" type="mesh" mesh="hull"/></body></worldbody>
        <contact><pair geom1="table" geom2="body" friction="{mu} {mu}" condim="3"/>
        <pair geom1="wall" geom2="body" friction="{0.2 * mu} {0.2 * mu}" condim="3"/></contact></mujoco>"""
        return mujoco.MjModel.from_xml_string(xml), tensor, com

    def rollout(self, x, actions, *, visual=True):
        model, tensor, com = self.model(x)
        data = mujoco.MjData(model)
        tracks = []
        wall = model.geom("wall").id
        default_quat = model.geom_quat[wall].copy()
        for a in actions:
            normal = np.array(getattr(a, "normal", (0, 1)))
            model.geom_pos[wall, :2] = normal * (5.0 if a.wall is None else a.wall)
            if tuple(normal) == (0, 1):
                model.geom_quat[wall] = default_quat
            else:
                model.geom_quat[wall] = Rotation.from_rotvec(
                    np.r_[normal[1], -normal[0], 0.0] * np.pi / 2
                ).as_quat()[[3, 0, 1, 2]]
            mujoco.mj_resetData(model, data)
            v = np.r_[a.xy, 0.0]
            if a.impulse:
                data.qvel[:3] = v / x[1]
                moment = np.array([0.0, 0.0, a.arm * np.linalg.norm(v)]) - np.cross(
                    com, v
                )
                data.qvel[3:] = np.linalg.solve(tensor, moment)
            else:
                data.qvel[:3] = v
            q = np.empty((N, 7))
            q[0] = data.qpos
            for i in range(1, N):
                mujoco.mj_step(model, data, nstep=HZ // FPS)
                q[i] = data.qpos
            if visual:
                q[:, :3] -= Rotation.from_quat(q[:, [4, 5, 6, 3]]).apply(com)
            tracks.append(q)
        return np.stack(tracks)
