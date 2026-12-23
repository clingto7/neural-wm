"""Capture matched frames on the same estimated Panda trajectory (#33)."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from m4_world import World, digest
from m4_world_check import capture
from m4_vision import Vision
from target_client import decode_camera


def paired(world, rows, goal):
    result = {}
    with Vision(world) as vision:
        for mode in ("native", "mixed"):
            start = perf_counter()
            for row in rows:
                world.data.time = row[0]
                world.data.qpos[:] = row[4:]
                frame = vision.capture(goal, mode)
                for name in ("top", "wrist"):
                    f = frame[name]
                    for key in ("K", "world_T_camera", "time_s"):
                        result.setdefault(f"{mode}_{name}_{key}", []).append(f[key])
                    rgb, z = decode_camera(f)
                    result.setdefault(f"{mode}_{name}_rgb", []).append(rgb)
                    result.setdefault(f"{mode}_{name}_depth_m", []).append(z)
            result[f"{mode}_seconds"] = perf_counter()-start
    return {k:np.asarray(v) for k,v in result.items()}


def check(root, out):
    out.mkdir()
    world = World(root)
    goal = [0., .14, .15]
    try:
        path, _ = capture(world, False)
        rows = path[::10]
        result = paired(world, rows, goal)
    finally:
        world.close()
    report = dict(goal_xy_yaw=goal, mujoco=mj.__version__, frames=len(rows),
                  manifest_sha256=digest(root/"manifest.json"))
    for mode in ("native", "mixed"):
        report[mode+"_pair_ms"] = 1000*float(result[mode+"_seconds"])/len(rows)
    for name in ("top", "wrist"):
        for key in ("K", "world_T_camera", "time_s"):
            np.testing.assert_array_equal(result[f"native_{name}_{key}"],
                                          result[f"mixed_{name}_{key}"])
        z = result[f"native_{name}_depth_m"]
        mixed = result[f"mixed_{name}_depth_m"]
        if not (np.isfinite(mixed).all() and mixed.min() > 0):
            raise ValueError("invalid mixed depth")
        if name == "top":
            # The entire estimated object is below 10 cm. Closer pixels belong
            # to known foreground equipment, even when crossing the footprint.
            near = z < .66
            np.testing.assert_array_equal(z[near], mixed[near])
            # MSAA boundary pixels can mix foreground with different backgrounds.
            interior = np.zeros_like(near)
            interior[:,1:-1,1:-1] = np.lib.stride_tricks.sliding_window_view(
                near, (3,3), axis=(1,2)).all(axis=(-1,-2))
            if not interior.any():
                raise ValueError("no foreground equipment")
            changed = np.any(result["native_top_rgb"] != result["mixed_top_rgb"], axis=-1)
            report["boundary_rgb_change_pixels"] = int((changed & near & ~interior).sum())
            report["interior_rgb_change_pixels"] = int((changed & interior).sum())

            report["known_foreground_pixels"] = int(near.sum())
        report[name+"_depth_change_pixels"] = int(np.count_nonzero(mixed != z))
    np.savez_compressed(out/"paired.npz", state=rows, **result)
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(check(args.world, args.out))
