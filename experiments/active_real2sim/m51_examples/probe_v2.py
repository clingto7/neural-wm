"""M5.1 v2. Inputs at runtime: one public scene on stdin.

v1 feedback (actual minus prediction, mm): A TCP/wrist/top -0.449/-0.651/
-0.018; B -0.802/-0.466/+0.239. Subtracting achieved encoder lift instead
leaves wrist residuals -0.202 and +0.336 mm. Orientation changed by 0.00354
and 0.00084 rad. Tracking explains part of the error; pose, changed sampling
and limited depth precision cannot be separated from these two frames.

v2 uses lateral parallax and depth above the dominant horizontal support.
It measures visible extent and relief, without assuming an object identity.
Thresholds and baseline are design choices, not calibrated error bounds.
"""
import base64
import json
import math
import statistics
import struct
import sys


def quaternion(r):
    a, b, c = [row[:3] for row in r[:3]]
    t = a[0] + b[1] + c[2]
    rows = [
        (1+t, c[1]-b[2], a[2]-c[0], b[0]-a[1]),
        (c[1]-b[2], 1+2*a[0]-t, a[1]+b[0], a[2]+c[0]),
        (a[2]-c[0], a[1]+b[0], 1+2*b[1]-t, b[2]+c[1]),
        (b[0]-a[1], a[2]+c[0], b[2]+c[1], 1+2*c[2]-t),
    ]
    q = rows[max(range(4), key=lambda i: rows[i][i])]
    norm = math.sqrt(sum(x*x for x in q))
    return [x/norm for x in q]


def largest_component(mask, width):
    best = []
    while mask:
        group = [mask.pop()]
        for i in group:
            neighbors = [i-width, i+width]
            if i % width:
                neighbors.append(i-1)
            if i % width < width-1:
                neighbors.append(i+1)
            for j in neighbors:
                if j in mask:
                    mask.remove(j)
                    group.append(j)
        if len(group) > len(best):
            best = group
    return best


def measure(cam):
    h, w = cam["rgb"]["shape"][:2]
    k, r = cam["K"], cam["world_T_camera"]
    raw = base64.b64decode(cam["depth_m"]["data"])
    points = {}
    for i, (depth,) in enumerate(struct.iter_unpack("<f", raw)):
        if not 0 < depth < 2:
            continue
        y = (i//w - k[1][2])/k[1][1]
        x = (i%w - k[0][2] - k[0][1]*y)/k[0][0]
        xyz = [row[3]+depth*(row[0]*x+row[1]*y+row[2]) for row in r[:3]]
        points[i] = (*xyz, depth)
    if not points:
        return None
    support = statistics.median(p[2] for p in points.values())
    mad = statistics.median(abs(p[2]-support) for p in points.values())
    threshold = max(0.008, 6*mad)
    group = largest_component({i for i,p in points.items()
                               if p[2]-support > threshold}, w)
    if len(group) < 20:
        return None
    xs, ys, zs, depths = [sorted(points[i][j] for i in group) for j in range(4)]
    n = len(group)
    return {
        "pixels": n, "centroid_uv": [sum(i%w for i in group)/n,
                                     sum(i//w for i in group)/n],
        "support_world_z_m": support, "height_threshold_m": threshold,
        "height_p10_p50_p90_m": [zs[int((n-1)*f)]-support for f in (.1,.5,.9)],
        "visible_world_xy_span_m": [xs[-1]-xs[0], ys[-1]-ys[0]],
        "median_depth_m": statistics.median(depths),
        "touches_border": any(i%w in (0,w-1) or i//w in (0,h-1) for i in group),
    }


def decide(scene):
    obs, cap = scene["initial"], scene["capabilities"]
    cam = obs["wrist"]
    r, k = cam["world_T_camera"], cam["K"]
    tcp = obs["encoder"]["world_T_tcp"]
    xyz = [row[3] for row in tcp[:3]]
    obj = measure(cam)
    dx = 0.0
    prediction = "Hold TCP pose; no isolated raised patch with sufficient pixels."
    expected = {}
    if obj:
        u, v = obj["centroid_uv"]
        d = obj["median_depth_m"]
        low, high = cap["workspace_m"]
        # Choose the feasible shift that keeps the patch closest to image center.
        candidates = [0.0, min(.035, max(0, high[0]-xyz[0])/2),
                      -min(.035, max(0, xyz[0]-low[0])/2)]
        def reproject(shift):
            y = (v-k[1][2])*d/k[1][1]
            x = ((u-k[0][2])*d-k[0][1]*y)/k[0][0]
            z = d-r[0][2]*shift
            x, y = x-r[0][0]*shift, y-r[0][1]*shift
            return [(k[0][0]*x+k[0][1]*y)/z+k[0][2], k[1][1]*y/z+k[1][2]]
        shifts = [s for s in candidates if abs(s) >= .005 and d-r[0][2]*s > 0]
        if shifts:
            dx = min(shifts, key=lambda s: abs(reproject(s)[0]-k[0][2]))
        expected = {"wrist_centroid_uv_px": reproject(dx),
                    "height_p50_m": obj["height_p10_p50_p90_m"][1]}
        prediction = ("If the patch is stationary and similarly visible, its wrist "
                      "centroid approaches the predicted pixel and its median height "
                      "above support stays constant. Newly exposed sides can shift both.")
    xyz[0] += dx
    frame = obs["frame"] + min(cap["max_chunk_ticks"], max(1, round(1.2/cap["tick_s"])))
    return {
        "hypothesis": "A connected raised region above the dominant wrist-view plane is a candidate object. A lateral view tests its relief and visible outline.",
        "parameters": {"version": 2, "world_dx_m": dx, "initial_wrist": obj},
        "preview": {"prediction": prediction, "expected": expected,
                    "check": "Repeat wrist segmentation at the endpoint. Reproject using measured camera poses before interpreting residuals. Compare height quantiles and visible XY spans; inspect the fixed top view for independent evidence of motion.",
                    "limits": "Dominant horizontal support and fixed wrist mount assumed. Largest region may merge clutter or split at occlusions. Spans describe only visible pixels."},
        "command": {"op": "trajectory", "level": "L1", "points": [
            {"frame": frame, "target": xyz+quaternion(tcp)}]},
    }


if __name__ == "__main__":
    print(json.dumps(decide(json.load(sys.stdin)), allow_nan=False))
