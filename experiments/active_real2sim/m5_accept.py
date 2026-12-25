"""Evaluator smoke run, not a learned policy or a success-rate experiment."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from m4_package import deploy, freeze
from m4_sandbox import execute, probe
from target_client import TargetClient

# Runs inside the frozen macOS sandbox. Only move a joint a small distance
# to exercise timing, sensing and deployment without solving the task.
POLICY = """
import json, sys, time
for index,line in enumerate(sys.stdin):
    packet = json.loads(line)
    obs = packet["observation"]
    if index == 0:
        assert set(obs) == {"frame","goal","encoder","top","wrist"}
        assert "rgb" in obs["goal"] or "center_m" in obs["goal"]
        q = obs["encoder"]["joint_rad"]
        q[0] += .035
        action = dict(op="trajectory",level="L0",points=[dict(frame=obs["frame"]+350,target=q)])
    elif index == 1:
        assert obs["ok"]
        time.sleep(.10)
        action = dict(op="sense")
    else:
        assert obs["frame"] >= 90
        action = dict(op="end_attempt",reason="stopped")
    print(json.dumps(action),flush=True)
"""


def exercise(c, root):
    cap = c.call("capabilities")
    assert cap["version"] == "m5.1"
    before = c.call("sense")
    assert set(before) == {"frame", "encoder", "top", "wrist"}
    explorer = root / "explorer"
    explorer.mkdir()
    result = execute(
        explorer,
        """
import json, sys
q = json.load(sys.stdin)["encoder"]["joint_rad"]
q[0] -= .03
print(json.dumps(dict(op="trajectory",level="L0",points=[dict(frame=180,target=q)])))
""",
        before,
    )
    if result["status"]:
        raise RuntimeError(result["stderr"])
    action = json.loads(result["stdout"])
    assert action["op"] == "trajectory"
    ack = c.call(**action)
    assert ack["ok"]
    time.sleep(0.3)
    after = c.call("sense")
    assert after["frame"] == 180 and "goal" not in after
    path = root / "snapshot.json"
    path.write_text(json.dumps(after))
    task = c.call("end_exploration", snapshot_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert task["phase"] == "development" and "example" in task["brief"]
    source = root / "package"
    source.mkdir()
    (source / "policy.json").write_text(
        json.dumps(
            {
                "entry": "policy.py",
                "permissions": ["L0"],
                "feedback": "closed_loop",
                "agent": None,
                "dependencies": {},
            }
        )
    )
    (source / "policy.py").write_text(POLICY)
    archive = root / "policy.zip"
    tag = freeze(source, archive)
    with (root / "actions").open("x") as log:
        for retry in (None, None, 0):
            result = deploy(
                c,
                archive,
                tag,
                task,
                isolated=True,
                retry=retry,
                record=lambda row: print(json.dumps(row), file=log),
            )
            assert result["phase"] == "rework"
    return tag


def check(args):
    root = args.out
    root.mkdir()
    private = root / "audit"
    cmd = [
        sys.executable,
        "-Bu",
        "m5_station.py",
        "--version",
        "m5.1",
        "--audit",
        str(private),
        "--panda",
        str(args.panda),
        "--mode",
        args.mode,
        "--task",
        args.task,
        "--seed",
        str(args.seed),
        "--split",
        args.split,
    ]
    if args.mesh:
        cmd.extend(["--mesh", str(args.mesh), "--scale", str(args.scale)])
    if args.bullet:
        cmd.append("--bullet")
    probe(args.panda, Path("m5_geometry.py"))
    with subprocess.Popen(cmd, stdin=-1, stdout=-1, text=True) as proc:
        try:
            tag = exercise(TargetClient(proc.stdout, proc.stdin), root)
        finally:
            proc.stdin.close()
            proc.stdout.read()
            if proc.wait():
                raise RuntimeError("station failed")
    events, scores = [], []
    with private.open() as stream:
        for line in stream:
            row = json.loads(line)
            if "lifecycle" in row:
                events.append(row["lifecycle"])
            if "evaluation" in row:
                scores.append(row["evaluation"])
    assert [(s["case"], s["trial"]) for s in scores] == [(0, 1), (1, 1), (0, 2)]
    assert [r["binding"]["policy"] for r in events if r["event"] == "deploy"] == [tag] * 3
    assert [r["reason"] for r in events if r["event"] == "end_attempt"] == ["stopped"] * 3
    assert [r["frame"] for r in events if r["event"] == "end_exploration"] == [180]
    summary = {
        "station": events[0],
        "policy": tag,
        "scores": scores,
        "frames": [r["frame"] for r in events if r["event"] == "end_attempt"],
        "peak_lag_s": max(r["peak_lag_s"] for r in events if r["event"] == "clock"),
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(args.mode, args.task, summary["frames"], summary["peak_lag_s"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("acceptance requires enabled assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panda", type=Path, required=True)
    p.add_argument("--mesh", type=Path)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=24)
    p.add_argument("--task", choices=["pose", "region"], required=True)
    p.add_argument("--mode", choices=["numeric", "image"], required=True)
    p.add_argument("--split", choices=["dev", "unseen"], default="dev")
    p.add_argument("--bullet", action="store_true")
    check(p.parse_args())
