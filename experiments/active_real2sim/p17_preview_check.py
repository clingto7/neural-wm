"""Score frozen previews on public M5.1 dev observations only."""
import json
import os
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from scipy.ndimage import map_coordinates

from m51_replay import model
from p17_clock import sample_ms, world_points
from p17_preview import preview
from p17_window import calibrate, digest, replay, surface
from p17_window_check import load


def silhouette(world, reference, camera, pose):
    mask, front, depth = surface(world, camera)
    height = max(b[5] for b in world["boxes_m"])
    y, x = np.indices(mask.shape)
    points = world_points(camera, np.c_[x.ravel()+.5, y.ravel()+.5], np.full(x.size, depth))
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, pose[3:])
    local = (points-pose[:3]) @ rotation.reshape(3, 3)
    ref = surface(world, reference)[0]
    offset = np.asarray(world["origin_m"]) + [0, 0, height]
    T = np.asarray(reference["world_T_camera"])
    xyz = (local + offset - T[:3, 3]) @ T[:3, :3]
    uv = xyz @ np.asarray(reference["K"]).T
    samples = (uv[:, :2]/uv[:, 2:] - .5).T[::-1]
    pred = map_coordinates(ref.astype(float), samples, order=0).reshape(mask.shape) > .5
    union = int(((pred | mask) & front).sum())
    return float((pred & mask & front).sum()/union) if union else None


def compare(saved, start, end, forecast, path, video, rows):
    if forecast["start"] != start.pin:
        raise ValueError("start mismatch")
    cmd = np.asarray(forecast["states"])
    q, _, hits = replay(model(saved, full=True), path, start, end)
    np.testing.assert_array_equal(q[0], cmd[0, 7:])
    measured = [(sample_ms(r["encoder"]), r["encoder"]["joint_rad"]) for r in rows]
    error = [cmd[t-start.tick, :7]-joints for t, joints in measured if start.tick < t <= end]
    photos = {}
    for row in video:
        t = sample_ms(row["top"])
        if start.tick < t <= end:
            photos[t] = [silhouette(saved["world"], video[0]["top"], row["top"], p[t-start.tick])
                         for p in (cmd[:, 7:], q)]
    return dict(start_ms=start.tick, end_ms=end, pin=start.pin,
                forecast_sha256=digest(forecast), joint_rms_rad=float(np.sqrt(np.mean(np.square(error)))),
                command_contact_ms=forecast["hits"], replay_contact_ms=hits,
                command_final=cmd[-1, 7:].tolist(), replay_final=q[-1].tolist(),
                delta_xyz_m=(cmd[-1, 7:10]-q[-1, :3]).tolist(),
                visible_iou_command_replay=photos)


def run(root, out):
    data, video, path = load(root)
    saved, rows = data["saved"], data["rows"]
    commands = data["actions"]
    out = Path(out)
    out.mkdir()
    results = {}
    for name, first, last in (("open", 0, 3), ("w1", 0, 1), ("w2", 1, 2), ("w3", 2, 3)):
        t = data["receipts"][first]["before"]
        end = commands[last-1]["points"][-1]["frame"]
        start = calibrate(saved["world"], rows+video, t, received=t)
        forecast = preview(saved, start, commands[first:last], os.environ["M4_PANDA"])
        pin = digest(forecast)
        file = out/(name+".json")
        file.write_text(json.dumps(forecast, allow_nan=False))
        sealed = json.loads(file.read_text())
        if digest(sealed) != pin:
            raise ValueError("preview seal mismatch")
        results[name] = compare(saved, start, end, sealed, path, video, rows)
    return results


if __name__ == "__main__":
    print(json.dumps(run(*sys.argv[1:]), allow_nan=False))
