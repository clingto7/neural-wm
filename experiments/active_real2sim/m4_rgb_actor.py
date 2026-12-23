"""Portable one-stroke visual actor. RGB, top calibration and estimated size only."""
import json
from pathlib import Path
import sys

import numpy as np

from m4_stroke import commands
from target_client import decode_camera


def encode(top, boxes):
    rgb, _ = decode_camera(top)
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    K = np.asarray(top["K"])
    T = np.asarray(top["world_T_camera"])
    boxes = np.asarray(boxes)

    def xy(mask, z):
        v, u = np.nonzero(mask)
        if len(v) < 60:
            raise ValueError("insufficient visual support")
        # Use the upper edge to avoid loss of the bottom of the region to overlap.
        lo, hi = np.quantile(u, [.01, .99])
        pixel = [(lo+hi)/2+.5, np.quantile(v, .01)+.5, 1.]
        direction = T[:3,:3] @ np.linalg.solve(K, pixel)
        return (T[:3,3] + direction * (z-T[2,3])/direction[2])[:2]

    obj = xy((r-b > 65) & (r-g > 24), boxes[:,5].max())
    obj[1] -= boxes[:,4].max()
    goal = xy((b-r > 60) & (g-r > 60), .0003)
    goal[1] -= .12  # development Region half-width
    return [*obj, 0.], np.clip((goal-obj-[0,.135])/[.06,.05], -1.5, 1.5)


def action(weights, features):
    x, y = features
    b, k, l, d, f = weights
    return np.clip([b+k*x, l*x, d+f*y], -1., 1.)


def main():
    weights = json.loads(Path("weights").read_text())
    boxes = json.loads(Path("world").read_text())
    pending = None
    for line in sys.stdin:
        packet = json.loads(line)
        if pending is None:
            if packet["task"]["task"] != "region":
                raise ValueError("this actor only supports Region")
            pose, features = encode(packet["observation"]["top"], boxes)
            pending = commands(pose, action(weights, features))
        reply = pending.pop(0) if pending else dict(op="end_attempt", reason="stopped")
        print(json.dumps(reply, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
