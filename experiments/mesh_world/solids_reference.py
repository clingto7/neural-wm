"""Synthetic f1 benchmark only. No access from the reconstruction or fitter."""

import sys
from pathlib import Path

import numpy as np
import pybullet as p
import trimesh
from scipy.spatial.transform import Rotation

from series_reference import TRAIN, WORLDS, export
from world import FPS, HZ, N


def objects():
    box = trimesh.creation.box([0.185, 0.106, 0.086]).vertices.copy()
    box[(box[:, 0] < 0) & (box[:, 2] > 0), 2] = -0.021
    yield "wedge", trimesh.convex.convex_hull(box)
    yield "puck", trimesh.creation.cylinder(0.081, 0.046, sections=24)
    base = trimesh.creation.box([0.145, 0.109, 0.13]).vertices.copy()
    base[base[:, 2] > 0, :2] *= 0.48
    yield "taper", trimesh.convex.convex_hull(base)


def motion(mesh, mu, mass, a):
    c = p.connect(p.DIRECT)
    try:
        p.setTimeStep(1 / HZ)
        p.setGravity(0, 0, -9.81)
        plane = p.createMultiBody(0, p.createCollisionShape(p.GEOM_PLANE))
        p.changeDynamics(plane, -1, lateralFriction=1.0)
        if a.wall:
            wall = p.createMultiBody(
                0,
                p.createCollisionShape(p.GEOM_BOX, halfExtents=[1, 0.01, 0.1]),
                basePosition=[0, a.wall + 0.01, 0.1],
            )
            p.changeDynamics(wall, -1, lateralFriction=0.2)
        inertia, axes = np.linalg.eigh(mesh.moment_inertia / mesh.volume)
        axes[:, 0] *= np.linalg.det(axes)
        principal = Rotation.from_matrix(axes)
        shape = p.createCollisionShape(p.GEOM_MESH, vertices=mesh.vertices.tolist())
        center = np.array([-0.12, 0, -mesh.bounds[0, 2] + 0.001])
        body = p.createMultiBody(
            mass,
            shape,
            basePosition=center,
            baseInertialFrameOrientation=principal.as_quat(),
        )
        p.changeDynamics(
            body,
            -1,
            localInertiaDiagonal=mass * inertia,
            lateralFriction=mu,
            linearDamping=0,
            angularDamping=0,
        )
        v = np.r_[a.xy, 0.0]
        arm = np.array([-0.12, 0, 0.052]) - center
        torque = np.cross(arm, v) + [0, 0, a.arm * np.linalg.norm(v)]
        omega = np.linalg.solve(mesh.moment_inertia * mass / mesh.volume, torque)
        p.resetBaseVelocity(
            body, v / mass if a.impulse else v, omega if a.impulse else [0] * 3
        )
        frames = []
        contact = False
        for t in range((N - 1) * HZ // FPS + 1):
            if t % (HZ // FPS) == 0:
                x, q = p.getBasePositionAndOrientation(body)
                r = Rotation.from_quat(q) * principal.inv()
                frames.append(np.r_[x, r.as_quat()[[3, 0, 1, 2]]])
            p.stepSimulation()
            if a.wall and any(j[9] > 0 for j in p.getContactPoints(body, wall)):
                contact = True
        assert contact == bool(a.wall)
        return frames
    finally:
        p.disconnect(c)


def prepare(root):
    for name, m in objects():
        path = root / name
        path.mkdir(parents=True, exist_ok=True)
        m.apply_translation(-m.center_mass)
        m.apply_transform(trimesh.transformations.rotation_matrix(0.43, [0, 0, 1]))
        np.savez(path / "reference.npz", vertices=m.vertices, faces=m.faces)
        q = np.array([motion(m, mu, mass, a) for mu, mass in WORLDS for a in TRAIN])
        np.save(path / "series.npy", q)
        for i, arr in enumerate(q):
            np.save(path / f"poses-{i}.npy", arr)
        print(name, q.shape, q[:, -1, :3])


if __name__ == "__main__":
    {"prepare": prepare, "export": export}[sys.argv[1]](Path(sys.argv[2]))
