"""Synthetic cup generator and evaluation oracle only. SI units."""

import sys
from pathlib import Path

import numpy as np
import pybullet as p
import trimesh
from scipy.spatial.transform import Rotation

from world import ACTIONS, FPS, HZ, MATERIALS, N


def ceramic():
    profile = [
        [0, 0],
        [0.056, 0],
        [0.058, 0.003],
        [0.058, 0.112],
        [0.057, 0.114],
        [0.052, 0.114],
        [0.051, 0.112],
        [0.051, 0.009],
        [0, 0.009],
    ]
    shell = trimesh.creation.revolve(profile, sections=96)
    arc = np.linspace(-np.pi / 2, np.pi / 2, 41)
    path = np.stack(
        [0.055 + 0.042 * np.cos(arc), np.zeros_like(arc), 0.060 + 0.035 * np.sin(arc)],
        1,
    )
    rings = []
    for pt, t in zip(path, arc, strict=True):
        normal = np.array([0.035 * np.cos(t), 0, 0.042 * np.sin(t)])
        normal /= np.linalg.norm(normal)
        rings.extend(
            pt + 0.008 * (np.cos(a) * normal + np.array([0, np.sin(a), 0]))
            for a in np.arange(16) * np.pi / 8
        )
    faces = []
    for i in range(len(path) - 1):
        for j in range(16):
            a = 16 * i + j
            b = 16 * i + (j + 1) % 16
            faces.extend([[a, b, a + 16], [b, b + 16, a + 16]])
    for i in range(1, 15):
        faces.extend([[0, i + 1, i], [640, 640 + i, 641 + i]])
    handle = trimesh.Trimesh(rings, faces)
    handle.fix_normals()
    mesh = shell + handle
    assert mesh.is_volume
    mesh.density = 1 / mesh.volume
    return mesh, path[::4]


def oracle(
    mu, v, offset=0.0, *, mass=1.0, anchor=None, wall=None, contacts=None, normal=(0, 1)
):
    mesh, path = ceramic()
    center = mesh.center_mass
    inertia, axes = np.linalg.eigh(mesh.moment_inertia)
    axes[:, 0] *= np.linalg.det(axes)
    principal = Rotation.from_matrix(axes)
    orientation = Rotation.from_euler("z", 0.36)
    client = p.connect(p.DIRECT)
    try:
        p.setTimeStep(1 / HZ)
        p.setGravity(0, 0, -9.81)
        plane = p.createMultiBody(0, p.createCollisionShape(p.GEOM_PLANE))
        shape = p.createCollisionShapeArray(
            shapeTypes=[p.GEOM_CYLINDER] + [p.GEOM_SPHERE] * len(path),
            radii=[0.056] + [0.008] * len(path),
            lengths=[0.114] + [0] * len(path),
            collisionFramePositions=[[0, 0, 0.057], *path.tolist()],
        )
        if wall is not None:
            nx, ny = normal
            barrier = p.createMultiBody(
                0,
                p.createCollisionShape(p.GEOM_BOX, halfExtents=[1, 0.01, 0.1]),
                basePosition=[nx * (wall + 0.01), ny * (wall + 0.01), 0.1],
                baseOrientation=Rotation.from_euler("z", np.arctan2(-nx, ny)).as_quat(),
            )
            p.changeDynamics(barrier, -1, lateralFriction=0.2)
        body = p.createMultiBody(
            mass,
            shape,
            basePosition=[-0.12, 0, 0],
            baseOrientation=orientation.as_quat(),
            baseInertialFramePosition=center.tolist(),
            baseInertialFrameOrientation=principal.as_quat(),
        )
        assert len(p.getCollisionShapeData(body, -1)) == len(path) + 1
        p.changeDynamics(
            body,
            -1,
            localInertiaDiagonal=(mass * inertia).tolist(),
            lateralFriction=mu,
            linearDamping=0,
            angularDamping=0,
        )
        p.changeDynamics(plane, -1, lateralFriction=1.0)
        impulse = mass * np.r_[v, 0.0]
        torque = np.array([0.0, 0.0, offset * np.linalg.norm(v)])
        if anchor is not None:
            center_world = np.asarray(p.getBasePositionAndOrientation(body)[0])
            torque += np.cross(np.r_[anchor[:2] - center_world[:2], 0.0], impulse)
        omega = orientation.apply(
            np.linalg.solve(mass * mesh.moment_inertia, orientation.inv().apply(torque))
        )
        p.resetBaseVelocity(body, impulse / mass, omega)
        out = []
        for i in range((N - 1) * HZ // FPS + 1):
            if i % (HZ // FPS) == 0:
                x, q = p.getBasePositionAndOrientation(body)
                rot = Rotation.from_quat(q) * principal.inv()
                out.append([*x, *rot.as_quat()[[3, 0, 1, 2]]])
            p.stepSimulation()
            if (
                contacts is not None
                and wall is not None
                and i < (N - 1) * HZ // FPS
                and any(c[9] > 0 for c in p.getContactPoints(body, barrier))
            ):
                contacts.append(i + 1)
        return np.array(out)
    finally:
        p.disconnect(client)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    mesh, _ = ceramic()
    print(mesh.center_mass, mesh.moment_inertia)
    np.savez(
        root / "reference.npz",
        vertices=mesh.vertices - mesh.center_mass,
        faces=mesh.faces,
    )
    for m in MATERIALS:
        q = oracle(m, ACTIONS["train"])
        print(m, q[[0, -1]])
        np.save(root / f"poses-{m}.npy", q)
