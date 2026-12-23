"""Maintainer-side real-time visual regression. Private scoring only on station exit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from m4_package import deploy, digest, freeze
from target_client import TargetClient


def run(policy, tag, out, panda, seed, cases, *, task_name="region", k=1, snapshot=None):
    if digest(policy) != tag:
        raise ValueError("unrecognized package")
    out.mkdir()
    args = [sys.executable, "-B", str(Path(__file__).with_name("m24_life_demo.py").resolve()),
            "serve", "--m4", "--realtime", "--panda", str(panda.resolve()),
            "--profile", "B", "--task", task_name, "--seed", str(seed),
            "--cases", str(cases), "--k", str(k), "--budget-s", "16", "--audit", str(out/"audit")]
    with subprocess.Popen(args, cwd=out, stdin=-1, stdout=-1, text=True) as station:
        client = TargetClient(station.stdout, station.stdin)
        try:
            if snapshot is None:
                (out/"snapshot").write_text(json.dumps(client.call("sense")))
            else:
                (out/"snapshot").write_bytes(snapshot.read_bytes())
            task = client.call("end_exploration", snapshot_sha256=digest(out/"snapshot"))
            with (out/"actions").open("x") as actions:
                for _ in range(cases):
                    reply = deploy(client, policy, tag, task, timeout_s=20.,
                                   record=lambda r: print(json.dumps(r), file=actions, flush=True))
                    if reply.get("phase") != "rework":
                        raise RuntimeError(reply)
        finally:
            station.stdin.close()
        if station.wait(timeout=15):
            raise RuntimeError("station failure")
    from m24_audit import checked
    from m4_eval import evaluate
    key = digest(out/"audit")
    result = evaluate(map(json.loads, checked(out/"audit", key).splitlines()))
    result.update(seed=seed, audit=key, policy=tag)
    (out/"evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(tag, result["first_success_rate"], [c[0]["score"] for c in result["cases"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--panda", type=Path, required=True)
    p.add_argument("--actor", type=Path, help="training output; omit for hold control")
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--cases", type=int, default=4)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir()
    if args.actor:
        package = args.actor/"actor.zip"
        tag = json.loads((args.actor/"result.json").read_text())["actor"]
    else:
        package = out/"hold.zip"
        tag = freeze(Path(__file__).with_name("m4_example"), package)
    run(package, tag, out/"station", args.panda, args.seed, args.cases)
