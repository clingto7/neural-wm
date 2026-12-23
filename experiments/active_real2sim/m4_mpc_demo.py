"""Run frozen development controllers in paired private workstations."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import sys

import mujoco as mj
from m4_package import deploy, digest, freeze
from m4_world import export, World
from m4_replay import model
from target_client import TargetClient


def package(estimate, out, pushes, side=False):
    src = out/"src"
    src.mkdir()
    shutil.copyfile(Path(__file__).with_name("m4_mpc.py"), src/"policy.py")
    if side:
        if pushes!=2:
            raise ValueError("side policy requires two strokes")
        (src/"policy.py").rename(src/"m4_mpc.py")
        shutil.copyfile(Path(__file__).with_name("m4_side.py"), src/"policy.py")
    cfg = dict(entry="policy.py", dependencies={k:version(k) for k in ("numpy","mujoco-core")},
               permissions=["L1"], feedback="closed_loop", agent=None)
    (src/"policy.json").write_text(json.dumps(cfg))
    (src/"controller.json").write_text(json.dumps(dict(pushes=pushes, boxes=estimate.saved["world"]["boxes_m"])))
    (src/"world").write_text(json.dumps(estimate.saved, sort_keys=True))
    mj.mj_saveModel(model(estimate.saved), str(src/"estimate.mjb"))
    return freeze(src, out/"package.zip")


def trial(estimate, out, panda, seed, cases, pushes, task_name):
    out.mkdir()
    tag = package(estimate, out, pushes)
    (out/"digest").write_text(tag+"\n")
    args = [sys.executable, "-B", str(Path(__file__).with_name("m24_life_demo.py").resolve()),
            "serve", "--m4", "--realtime", "--panda", str(panda), "--profile", "B",
            "--task", task_name, "--seed", str(seed), "--cases", str(cases), "--budget-s", "16", "--audit", str(out/"audit")]
    with subprocess.Popen(args, cwd=out, stdin=-1, stdout=-1, text=True) as station:
        client = TargetClient(station.stdout, station.stdin)
        task = client.call("end_exploration", snapshot_sha256=digest(out/"src/world"))
        with (out/"actions").open("x") as actions:
            for _ in range(cases):
                try:
                    result = deploy(client, out/"package.zip", tag, task,
                                    record=lambda row:print(json.dumps(row), file=actions, flush=True))
                except RuntimeError as exc:
                    result = dict(error=str(exc))
                print(pushes, result.get("phase",result.get("error")), flush=True)
                if result.get("phase") == "terminated":
                    break
        station.stdin.close()
        if station.wait(timeout=10):
            raise RuntimeError("station failed")
    print(digest(out/"audit"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("panda", type=Path)
    parser.add_argument("--cases",type=int,default=3)
    parser.add_argument("--seed",type=int,default=24)
    parser.add_argument("--pushes",type=int,nargs="+",default=[0,1,2],choices=[0,1,2])
    parser.add_argument("--task",choices=["pose","region"],default="pose")
    args = parser.parse_args()
    base = args.out.resolve()
    base.mkdir()
    export(json.loads(args.snapshot.read_text()), args.panda.resolve(), base/"estimate")
    estimate = World(base/"estimate")
    for n in args.pushes:
        trial(estimate,base/f"p{n}",args.panda.resolve(),args.seed,args.cases,n,args.task)
