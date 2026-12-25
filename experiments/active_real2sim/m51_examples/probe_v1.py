"""v1: a vertical baseline isolates depth response without an object model.

Priors: camera coordinates and command semantics from m51_input.md; all
calibration, depths, starting pose and workspace bounds from the input scene.
The experimental model assumes a rigid wrist mount and a locally horizontal,
stationary surface under the principal ray. Both assumptions are testable.
"""

import base64
import json
import math
import statistics
import struct
import sys


def orientation(matrix):
    """Extract wxyz using the largest component for stability near 180 deg."""
    a, b, c = [row[:3] for row in matrix[:3]]
    trace = a[0] + b[1] + c[2]
    candidates = [
        [1 + trace, c[1] - b[2], a[2] - c[0], b[0] - a[1]],
        [c[1] - b[2], 1 + 2*a[0] - trace, a[1] + b[0], a[2] + c[0]],
        [a[2] - c[0], a[1] + b[0], 1 + 2*b[1] - trace, b[2] + c[1]],
        [b[0] - a[1], a[2] + c[0], b[2] + c[1], 1 + 2*c[2] - trace],
    ]
    index = max(range(4), key=lambda i: candidates[i][i])
    q = candidates[index]
    return [value / math.sqrt(sum(x*x for x in q)) for value in q]


def depth_patch(cam):
    """Measure a 7x7 patch around the principal point, ignoring missing depth."""
    h, w = cam["rgb"]["shape"][:2]
    k = cam["K"]
    u, v = round(k[0][2]), round(k[1][2])
    raw = base64.b64decode(cam["depth_m"]["data"])
    samples = []
    for y in range(max(0, v-3), min(h, v+4)):
        for x in range(max(0, u-3), min(w, u+4)):
            z, = struct.unpack_from("<f", raw, 4*(y*w+x))
            if math.isfinite(z) and z > 0:
                samples.append(z)
    if not samples:
        raise ValueError("No valid depth near the principal point")
    median = statistics.median(samples)
    mad = statistics.median(abs(z-median) for z in samples)
    return median, mad


def probe(scene):
    cap, obs = scene["capabilities"], scene["initial"]
    pose = obs["encoder"]["world_T_tcp"]
    xyz = [row[3] for row in pose[:3]]
    lift = min(0.020, (cap["workspace_m"][1][2] - xyz[2]) / 2)
    wrist = obs["wrist"]
    ray_z = wrist["world_T_camera"][2][2]
    if lift <= 0 or ray_z > -0.8:
        raise ValueError("Probe requires upward clearance and a downward wrist view")
    end = obs["frame"] + min(round(1.0/cap["tick_s"]), cap["max_chunk_ticks"])
    baseline, mad = depth_patch(wrist)
    top, top_mad = depth_patch(obs["top"])
    delta = -lift/ray_z
    target = [xyz[0], xyz[1], xyz[2] + lift] + orientation(pose)
    return {
        "hypothesis": "With fixed wrist orientation, lifting over a stationary horizontal patch increases its axial depth. A fixed top camera supplies a drift control.",
        "parameters": {"version": 1, "lift_m": lift, "patch_radius_px": 3,
                       "wrist_initial_m": baseline, "top_initial_m": top,
                       "wrist_mad_m": mad, "top_mad_m": top_mad},
        "preview": {
            "prediction": (f"At frame {end}, TCP z={target[2]:.6f} m. Wrist patch "
                           f"median={baseline+delta:.6f} m (change {delta:+.6f} m); "
                           f"top patch median={top:.6f} m (change 0 m)."),
            "check": "First compare encoder lift and orientation, then both patch medians. A depth residual with correct pose may indicate occlusion, slope or calibration error.",
        },
        "command": {"op": "trajectory", "level": "L1",
                    "points": [{"frame": end, "target": target}]},
    }


if __name__ == "__main__":
    print(json.dumps(probe(json.load(sys.stdin)), allow_nan=False))
