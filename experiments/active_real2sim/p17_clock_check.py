"""A1 development acceptance. Only observations.json enters scoring."""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from m51_replay import motion
from m51_views import compare
from p17_clock import receipt, rigid, visible, world_points
from target_client import decode_camera


def score(log, panda):
    cap = log["capabilities"]
    if (cap["version"], cap["units"], cap["tick_s"]) != ("m5.1", ["m", "rad", "s"], .001):
        raise ValueError("station units")
    rows = log["rows"]
    actions = log["actions"]
    if log["failure"] or len(actions) != 12 or len(rows) != 13:
        raise ValueError("incomplete dev24 sweep")
    poses = motion(rows, panda).pose
    decisions, depths = [], []
    for i, row in enumerate(rows):
        frame = row["frame"]
        if frame != (100*i+10 if i else 0):
            raise ValueError("unexpected decision frame")
        samples = visible(rows, frame)
        times = {k: [v["sample_ms"], v["received_ms"]] for k, v in samples.items()}
        if times != dict(top=[100*i, frame], wrist=[100*i, frame], encoder=[frame, frame]):
            raise ValueError(f"unexpected clocks at {frame}: {times}")
        command = receipt(actions[i-1], frame) if i else None
        if i and (command["endpoints_ms"] != [frame] or
                  command["accepted_ms"] != rows[i-1]["frame"]):
            raise ValueError("command timing")
        tcp = rigid(row["encoder"]["world_T_tcp"])
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, poses[frame, 3:])
        expected = np.c_[rotation.reshape(3, 3), poses[frame, :3]]
        if np.max(abs(tcp[:3]-expected)) > 1e-6:
            raise ValueError(f"encoder FK at {frame}")
        for key in ("top", "wrist"):
            camera = row[key]
            rigid(camera["world_T_camera"])
            if camera["K"] != rows[0][key]["K"]:
                raise ValueError(f"{key} intrinsics at {frame}")
        # Offline diagnostic only. At these stops the encoder is 10 ms newer.
        mount = np.linalg.inv(tcp) @ row["wrist"]["world_T_camera"]
        if not i:
            initial_mount = mount
        delta = np.abs(mount - initial_mount)
        if delta[:3, 3].max() > .005 or delta[:3, :3].max() > .015:
            raise ValueError(f"wrist mount at {frame}")
        top = row["top"]
        if top["world_T_camera"] != rows[0]["top"]["world_T_camera"]:
            raise ValueError(f"top mount at {frame}")
        depth = decode_camera(top)[1]
        depths.append(depth[10:15, 10:15])
        xyz = world_points(top, [[80.5, 80.5]], [depth[80, 80]])
        decisions.append(dict(frame=frame, sample_and_receipt_ms=times, preceding=command,
                              centre_m=xyz.tolist(), contact="unobserved"))
    overlap = compare(rows)
    noise = float(np.std(depths, axis=0).mean())
    if not (overlap["pairs"] == 13 and overlap["overlap_samples"] >= 80000
            and overlap["median_mm"] <= 3 and noise <= .002):
        raise ValueError(f"RGB-D calibration or noise: {overlap}, {noise}")
    return dict(decisions=decisions, overlap=overlap, patch_std_m=noise,
                interaction_ms=rows[-1]["frame"], seed=24, split="dev", profile="B")


if __name__ == "__main__":
    root = Path(sys.argv[2]).resolve()
    panda = os.environ["M4_PANDA"]
    if sys.argv[1] == "collect":
        from m51_fusion_check import collect
        collect(root, SimpleNamespace(seed=24, panda=panda, mesh=None))
    elif sys.argv[1] == "score":
        raw = (root/"observations.json").read_bytes()
        print(json.dumps(dict(score(json.loads(raw), panda),
                              sha256=hashlib.sha256(raw).hexdigest()), allow_nan=False))
    else:
        raise SystemExit("collect|score DIRECTORY")
