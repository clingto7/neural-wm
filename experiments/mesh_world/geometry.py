"""Upright box prior. Inputs are calibrated observations and a z-up mesh only."""

import numpy as np
from scipy.spatial import ConvexHull


def rectangle(xy):
    hull = xy[ConvexHull(xy).vertices]
    edges = np.roll(hull, -1, axis=0) - hull
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    c, s = np.cos(angles), np.sin(angles)
    bases = np.stack([c, s, -s, c], axis=1).reshape(-1, 2, 2)
    extent = np.ptp(xy @ bases.transpose(0, 2, 1), axis=1)
    k = extent.prod(1).argmin()
    u = bases[k, extent[k].argmax()]
    if u[0] < 0:
        u = -u
    return np.array([u, [-u[1], u[0]]])


def align(depth, instance, k, eye, camera, vertices):
    """Estimate tabletop and OBB. Requires visible top and table-dominated background."""
    y, x = np.nonzero(np.isfinite(depth) & (depth > 0))
    rays = np.column_stack((x + 0.5, y + 0.5, np.ones(len(x)))) @ np.linalg.inv(k).T
    points = eye + (rays * depth[y, x, None]) @ camera
    obj = instance[y, x].astype(bool)
    if min(obj.sum(), (~obj).sum()) < 50:
        raise ValueError("insufficient object or table evidence")
    floor = np.median(points[~obj, 2])
    if np.median(abs(points[~obj, 2] - floor)) > 0.005:
        raise ValueError("background does not support a horizontal table")
    visible = points[obj]
    height = np.median(np.sort(visible[:, 2])[-max(20, len(visible) // 5) :]) - floor
    top = visible[abs(visible[:, 2] - floor - height) < 0.003, :2]
    if height <= 0.005 or len(top) < 30:
        raise ValueError("cannot verify box top")
    axes = rectangle(top)
    footprint = top @ axes.T
    size = np.r_[np.ptp(footprint, axis=0), height]
    center = np.r_[(footprint.min(0) + footprint.max(0)) / 2 @ axes, floor + height / 2]
    raw = np.column_stack(
        (vertices[:, :2] @ rectangle(vertices[:, :2]).T, vertices[:, 2])
    )
    if np.any(np.ptp(raw, axis=0) <= 0):
        raise ValueError("degenerate mesh")
    visual = ((raw - raw.min(0)) / np.ptp(raw, axis=0) - 0.5) * size
    return {
        "local_vertices": visual,
        "half": np.ptp(visual, axis=0) / 2,
        "center": center,
        "yaw": np.arctan2(*axes[0, ::-1]),
        "floor": floor,
    }
