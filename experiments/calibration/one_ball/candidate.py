"""Geometry-only hypothesis for a box room with one isolated sphere."""
import sys
import numpy as np


def propose(points):
    xyz = np.asarray(points, dtype=np.float64)
    # Large constant-coordinate surfaces in the world frame. This assumption
    # belongs to the candidate generator, never to the upstream data format.
    on_plane = np.zeros(len(xyz), dtype=bool)
    planes = []
    for axis, coords in enumerate(xyz.T):
        bins, counts = np.unique(np.rint(coords*1000), return_counts=True)
        for mm in bins[counts > .01*len(xyz)]:
            planes.append((axis, mm/1000))
            on_plane |= abs(coords-mm/1000) < .001
    p = xyz[~on_plane]
    if len(p) < 20:
        raise ValueError('Insufficient non-planar evidence')
    # ||p-c||^2 = r^2, solve for c and r^2 - ||c||^2.
    solution, _, rank, _ = np.linalg.lstsq(
        np.column_stack((2*p, np.ones(len(p)))), (p*p).sum(1), rcond=None)
    center = solution[:3]
    squared = solution[3]+center@center
    if rank != 4 or squared <= 0:
        raise ValueError('Degenerate sphere candidate')
    radius = np.sqrt(squared)
    residual = np.linalg.norm(p-center, axis=1)-radius
    if np.sqrt(np.mean(residual**2)) > .002:
        raise ValueError('Remaining geometry inconsistent with one sphere')
    return planes, center, radius, ~on_plane


if __name__ == '__main__':
    with np.load(sys.argv[1], allow_pickle=False) as cloud:
        planes, center, radius, mask = propose(cloud['xyz_m'])
    print('Planes (axis, m)', planes)
    print('Sphere center (m)', center, 'radius (m)', radius, 'samples', mask.sum())
