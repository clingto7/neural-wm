"""Paired development deployments. Only the station's contact implementation changes."""
import argparse
import json
from pathlib import Path
import subprocess

from m4_eval import evaluate
from m4_package import deploy, digest
from target_client import TargetClient


def run(package, out, python, panda, task, seed, cases):
    out.mkdir()
    tag = (package/"digest").read_text().strip()
    if digest(package/"package.zip") != tag:
        raise ValueError("package mismatch")
    for engine in ("mujoco", "bullet"):
        root = out/engine
        root.mkdir()
        audit = root/"audit"
        args = [str(python), "-B", str(Path(__file__).with_name("m24_life_demo.py").resolve()),
                "serve", "--m4", "--realtime", "--panda", str(panda.resolve()), "--profile", "B",
                "--task", task, "--seed", str(seed), "--cases", str(cases), "--budget-s", "16",
                "--audit", str(audit)]
        if engine == "bullet":
            args.append("--bullet")
        with subprocess.Popen(args, cwd=root, stdin=-1, stdout=-1, text=True) as station:
            client = TargetClient(station.stdout, station.stdin)
            brief = client.call("end_exploration", snapshot_sha256=digest(package/"src/world"))
            with (root/"actions").open("x") as actions:
                for _ in range(cases):
                    try:
                        result = deploy(client, package/"package.zip", tag, brief,
                                        record=lambda row:print(json.dumps(row), file=actions, flush=True))
                    except RuntimeError as exc:
                        result = dict(error=str(exc))
                    print(engine, result.get("phase",result.get("error")), flush=True)
                    if result.get("phase") == "terminated":
                        break
            station.stdin.close()
            if station.wait(timeout=10):
                raise RuntimeError("station failed")
        report = evaluate(map(json.loads, audit.read_text().splitlines()))
        report.update(audit_sha256=digest(audit))
        (root/"evaluation.json").write_text(json.dumps(report,indent=2))
        print([a["score"] for r in report["cases"] for a in r], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "out", "python", "panda"):
        p.add_argument(name, type=Path)
    p.add_argument("--task",choices=["pose","region"],default="region")
    p.add_argument("--seed",type=int,default=24)
    p.add_argument("--cases",type=int,default=3)
    run(**vars(p.parse_args()))
