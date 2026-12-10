"""Convert published world-space trajectories and collision meshes to solver inputs."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from . import physics

DATA = Path(__file__).resolve().parents[1] / "data"


@lru_cache(maxsize=None)
def mesh(shape, directory=DATA / "meshes"):
    vertices, faces = [], []
    for line in (directory / f"{shape}.obj").read_text().splitlines():
        fields = line.split()
        if fields[:1] == ["v"]:
            vertices.append(list(map(float, fields[1:4])))
        if fields[:1] == ["f"]:
            poly = [int(x.split("/")[0]) - 1 for x in fields[1:]]
            faces.extend((poly[0], poly[k], poly[k+1]) for k in range(1, len(poly)-1))
    return np.array(vertices), np.array(faces)


def hull_inertia(vertices, mass):
    """Uniform convex hull about the published local origin (inside all three meshes)."""
    triangles = vertices[ConvexHull(vertices).simplices]
    volumes = abs(np.linalg.det(triangles)) / 6
    sums = triangles.sum(axis=1)
    moment = np.einsum("t,ti,tj->ij", volumes, sums, sums)
    moment += np.einsum("t,tki,tkj->ij", volumes, triangles, triangles)
    moment *= mass / (20 * volumes.sum())
    return np.trace(moment) * np.eye(3) - moment


@dataclass
class Scene:
    bodies: list
    arrays: dict
    dt: float
    gravity: np.ndarray
    margin: float

    def state(self, frame):
        a = self.arrays
        p = np.vstack((a["positions"][frame], np.zeros(3)))
        q = np.vstack((a["quaternions"][frame][:, [1, 2, 3, 0]], [0., 0., 0., 1.]))
        v = np.vstack((a["velocities"][frame], np.zeros(3)))
        w = np.vstack((a["angular_velocities"][frame], np.zeros(3)))
        return physics.State(p, q, v, w)


def load_scene(path, count=128, mesh_dir=DATA / "meshes"):
    with np.load(path, allow_pickle=False) as archive:
        a = dict(archive)
    bodies = []
    for i, shape in enumerate(a["shape"]):
        vertices, faces = mesh(str(shape), mesh_dir)
        vertices = vertices * a["size"][i]
        mass = a["mass"][i]
        bodies.append(physics.mesh_body(
            vertices, faces, mass, hull_inertia(vertices, mass), count=count, seed=100+i,
            radius=.075, friction=a["friction"][i], restitution=a["restitution"][i]))
    bodies.append(physics.table_body(half_extent=9., spacing=.14, radius=.075,
                                     friction=float(a["floor_friction"]),
                                     restitution=float(a["floor_restitution"])))
    return Scene(bodies, a, 1 / float(a["frame_rate"]), a["gravity"], 0.)
