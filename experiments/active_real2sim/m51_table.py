"""Public m5.1 top-view estimator for a dominant horizontal rectangle."""

import numpy as np

from target_client import decode_camera


def estimate(observation):
    camera = observation["top"]
    _, depth = decode_camera(camera)
    pose = np.asarray(camera["world_T_camera"])
    # m5.1 ceiling camera looks down, u along +x and v along -y.
    if not np.allclose(pose[:3, :3], np.diag([1, -1, -1]), atol=1e-6):
        raise ValueError("expected aligned ceiling camera")
    valid = np.isfinite(depth) & (depth > 0)
    z = float(pose[2, 3]) - depth.astype(float)
    if valid.sum() < 25:
        raise ValueError("insufficient valid depth")
    height = np.median(z[valid])
    surface = valid & (np.abs(z - height) < .005)
    if surface.sum() <= depth.size / 2:
        raise ValueError("no dominant horizontal plane")
    height = np.median(z[surface])

    k = np.asarray(camera["K"])
    bounds, support, votes = [], [], []
    beyond = valid & (z < height - .01)
    for axis, step in ((0, -1), (0, 1), (1, 1), (1, -1)):
        mask = surface if axis == 0 else surface.T
        background = beyond if axis == 0 else beyond.T
        lines = np.flatnonzero(mask.any(axis=1))
        pixels = mask[lines, ::-step].argmax(axis=1)
        if step == 1:
            pixels = mask.shape[1] - 1 - pixels
        # Require a depth drop outside the last inlier, never a foreground silhouette.
        neighbor = pixels + step
        visible = (neighbor >= 0) & (neighbor < mask.shape[1])
        visible &= background[lines, neighbor.clip(0, mask.shape[1] - 1)]
        scale = pose[axis, axis] * (pose[2, 3] - height) / k[axis, axis]
        values = pose[axis, 3] + scale * (pixels + .5 + step / 2 - k[axis, 2])
        # Outer 5% trims isolated outliers without requiring majority visibility.
        edge = float(np.quantile(values, .05 if step * scale < 0 else .95, method="nearest"))
        count = int(np.sum(visible & (np.abs(values - edge) <= abs(scale))))
        votes.append(count)
        bounds.append(edge if count >= max(5, len(lines) / 10) else None)
        support.append(edge)
    return dict(schema="m51-table-1", frame=observation["frame"], time_s=camera["time_s"],
                top_m=float(height), bounds_m=bounds, support_m=support, edge_votes=votes,
                inliers=int(surface.sum()), rms_m=float(np.sqrt(np.mean((z[surface]-height)**2))))


def table_geom(table):
    """MuJoCo box attributes in world metres. Thickness is a modeling prior."""
    if table["schema"] != "m51-table-1":
        raise ValueError("unsupported table")
    left, right, bottom, top = table["support_m"]
    z = table["top_m"]
    if not np.isfinite([left, right, bottom, top, z]).all() or left >= right or bottom >= top:
        raise ValueError("invalid support")
    return dict(type="box", pos=[(left+right)/2, (bottom+top)/2, z-.015],
                size=[(right-left)/2, (top-bottom)/2, .015])


def capture(client):
    if client.call("capabilities")["version"] != "m5.1":
        raise ValueError("expected m5.1")
    return estimate(client.call("sense"))


if __name__ == "__main__":
    import json
    import sys

    from target_client import TargetClient

    result = capture(TargetClient(sys.stdin, sys.stdout))
    with open(sys.argv[1], "x") as output:
        json.dump(result, output, allow_nan=False)
