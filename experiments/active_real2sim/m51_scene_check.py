"""Local evaluator. Only the station receives the development seed."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def check(root, seed):
    folder = root/str(seed)
    folder.mkdir()
    station = [sys.executable, "-B", str(Path("m5_station.py").resolve()),
               "--version", "m5.1", "--profile", "B", "--split", "dev", "--seed", str(seed),
               "--panda", os.environ["M4_PANDA"], "--audit", str(folder/"station.audit")]
    method = [sys.executable, "-B", str(Path("m51_scene.py").resolve())]
    paths = ["world", "actions.json"]
    with (folder/"station.log").open("x") as log, (folder/"method.log").open("x") as errors:
        with subprocess.Popen(station, cwd=folder, stdin=-1, stdout=-1, stderr=log) as proc:
            try:
                subprocess.run([*method, "capture", *paths], cwd=folder, stdin=proc.stdout,
                               stdout=proc.stdin, stderr=errors, check=True, timeout=60)
            finally:
                proc.stdin.close()
                proc.stdout.read()
        if proc.returncode:
            raise RuntimeError("station failed")
        result = json.loads(subprocess.check_output([*method, "replay", *paths], cwd=folder,
                                                   stderr=errors, timeout=60))
    w = json.loads((folder/"world/snapshot.json").read_text())["world"]
    result.update(rgb=w["rgb"], pixels=w["object_pixels"], robot=w["robot_pixels"],
                  start=[w["table"]["frame"], w["table"]["time_s"], w["encoder_time_s"]],
                  boxes=len(w["boxes_m"]), origin_m=w["origin_m"])
    (folder/"result.json").write_text(json.dumps(result, indent=2))
    print(seed, {k:v for k,v in result.items() if k != "qpos"}, flush=True)
    if (result["start"] != [0,0,0] or not result["robot"] or result["frame"] != 5400
            or not min(result["tip_frames"], result["table_frames"])
            or np.linalg.norm(result["delta_m"][:2]) < .005):
        raise RuntimeError("failed interaction check")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir()
    failures = []
    for seed in (24, 91, 42):
        try:
            check(root, seed)
        except (RuntimeError, subprocess.SubprocessError) as exc:
            failures.append(seed)
            print(seed, exc, file=sys.stderr)
    if failures:
        sys.exit(f"failed seeds {failures}")
