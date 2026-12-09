"""Frame-level physical measurements on moving bodies (world SI, xyzw)."""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .scene import mesh


def state_errors(state, reference, body_ids):
    ids = np.asarray(body_ids, dtype=int)
    angle = (Rotation.from_quat(state.quaternion[ids]).inv()
             * Rotation.from_quat(reference.quaternion[ids])).magnitude()
    return dict(position_m=np.linalg.norm(state.position[ids] - reference.position[ids], axis=1),
                rotation_rad=angle,
                velocity_m_s=np.linalg.norm(state.velocity[ids] - reference.velocity[ids], axis=1),
                omega_rad_s=np.linalg.norm(state.omega[ids] - reference.omega[ids], axis=1))


class MeshMeasurements:
    """Table depth uses exact mesh vertices. Pair depth is a convex-hull vertex proxy."""
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as scene:
            self.vertices = []
            self.planes = []
            for shape, scale in zip(scene["shape"], scene["size"]):
                raw, _ = mesh(str(shape))
                vertices = raw * scale
                hull = ConvexHull(vertices)
                self.vertices.append(vertices[hull.vertices])
                self.planes.append(np.unique(hull.equations.round(12), axis=0))

    def penetration(self, state, body_ids):
        ids = set(body_ids)
        world = []
        rotations = Rotation.from_quat(state.quaternion[:-1]).as_matrix()
        for idx, local in enumerate(self.vertices):
            world.append(np.einsum("ni,ji->nj", local, rotations[idx]) + state.position[idx])
        table = max(0., -min(world[i][:, 2].min() for i in ids))
        pair_depth = 0.
        for i, a in enumerate(world):
            for j, b in enumerate(world[:i]):
                if i not in ids and j not in ids:
                    continue
                if np.any(a.max(0) < b.min(0)) or np.any(b.max(0) < a.min(0)):
                    continue
                for points, host in ((a, j), (b, i)):
                    local = np.einsum("ni,ij->nj", points - state.position[host], rotations[host])
                    planes = self.planes[host]
                    signed = np.einsum("ni,ji->nj", local, planes[:, :3]) + planes[:, 3]
                    pair_depth = max(pair_depth, float(-signed.max(axis=1).min()))
        return table, pair_depth
