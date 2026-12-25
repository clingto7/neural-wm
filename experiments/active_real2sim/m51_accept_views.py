"""Local paired evaluator. Only the evaluator launches stations and reads audits."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from m51_views import capture, compare
from target_client import TargetClient


def plan(reset, moving):
    q = reset["encoder"]["joint_rad"]
    yield 1, [9.0] * 7  # deliberate limit rejection
    for i in range(1, 13):
        target = q.copy()
        if moving:
            target[0] += .018 * i
        yield 100*i + 10, target


def run(root, panda, moving):
    name = "moving" if moving else "static"
    audit = root / (name + ".audit")
    cmd = [sys.executable, "-B", str(Path(__file__).with_name("m5_station.py").resolve()), "--version", "m5.1",
           "--panda", str(Path(panda).resolve()), "--audit", str(audit.resolve()), "--profile", "C",
           "--seed", "24", "--split", "dev"]
    with subprocess.Popen(cmd, cwd=root, stdin=-1, stdout=-1, text=True) as proc:
        try:
            log = capture(TargetClient(proc.stdout, proc.stdin), lambda obs: plan(obs, moving))
        finally:
            proc.stdin.close()
            proc.stdout.read()
            if proc.wait():
                raise RuntimeError("station failed")
    path = root / (name + ".json")
    path.write_text(json.dumps(log))
    metrics = compare(json.loads(path.read_text())["rows"])
    events = [json.loads(line).get("lifecycle", {}) for line in audit.read_text().splitlines()]
    end, = [e for e in events if e.get("event") == "end_exploration"]
    metrics.update(wall_s=log["wall_s"], interaction_s=log["interaction_s"],
                   rejected=[a["before"] for a in log["actions"] if not a["reply"].get("ok")],
                   contact_ticks=end["contact_ticks"], reason=end["reason"], frame=end["frame"],
                   peak_lag_s=max(e["peak_lag_s"] for e in events if e.get("event") == "clock"))
    print(name, metrics)
    if log["failure"] or metrics["rejected"] != [0] or end["frame"] != 1210 or not metrics["pairs"]:
        raise RuntimeError("incomplete run")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--panda", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    results = [run(args.out, args.panda, moving) for moving in (False, True)]
    if results[1]["wrist_path_m"] <= results[0]["wrist_path_m"]:
        raise RuntimeError("no measured sweep")
    (args.out / "summary.json").write_text(json.dumps(results, indent=2))
