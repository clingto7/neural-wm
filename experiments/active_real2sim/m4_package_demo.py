"""Maintainer-only end-to-end protocol regression. Runs the checked-in hold example."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from m4_package import deploy, digest, freeze
from target_client import TargetClient


def run(out, panda):
    out.mkdir()
    here = Path(__file__).resolve().parent
    archive = out/"hold.zip"
    tag = freeze(here/"m4_example", archive)
    (out/"digest").write_text(tag+"\n")
    args = [sys.executable, "-B", str(here/"m24_life_demo.py"), "serve", "--m4", "--realtime",
            "--panda", str(panda), "--profile", "B", "--seed", "24", "--cases", "2",
            "--budget-s", "2", "--audit", str(out/"audit")]
    with subprocess.Popen(args, cwd=out, stdin=-1, stdout=-1, text=True) as station:
        client = TargetClient(station.stdout, station.stdin)
        (out/"snapshot").write_text(json.dumps(client.call("sense")))
        brief = client.call("end_exploration", snapshot_sha256=digest(out/"snapshot"))
        with (out/"actions").open("x") as actions:
            for _ in range(2):
                result = deploy(client, archive, tag, brief, timeout_s=3.,
                                record=lambda r: print(json.dumps(r), file=actions, flush=True))
                if result.get("phase") != "rework":
                    raise RuntimeError(result)
        station.stdin.close()
        if station.wait(timeout=10):
            raise RuntimeError("station failed")
    print(digest(out/"audit"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--panda", required=True, type=Path)
    args = parser.parse_args()
    run(args.out.resolve(), args.panda.resolve())
