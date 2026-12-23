"""One fixed probe in a separate real-time station, using only the public stream."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from target_client import TargetClient


def record(client, out):
    def path(*points):
        return dict(op="trajectory", level="L1", waypoints=[
            dict(steps=n, target=p) for n, p in points])
    commands = [dict(op="sense"), path((700, [.007, -.16, .19]), (1450, [.007, -.16, .029])),
                path((1450, [.007, -.02, .029]), (1400, [.007, -.02, .19]),
                     (1300, [0., -.16, .19])), dict(op="sense")]
    with (out/"public.jsonl").open("x") as stream:
        for req in commands:
            reply = client.call(**req)
            if "error" in reply or "phase" in reply:
                raise RuntimeError("interrupted probe")
            print(json.dumps(reply, allow_nan=False), file=stream)
    (out/"commands.json").write_text(json.dumps(commands))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("panda", type=Path)
    args = p.parse_args()
    base = args.out.resolve()
    base.mkdir()
    cmd = [sys.executable, "-B", str(Path(__file__).with_name("m24_life_demo.py").resolve()),
           "serve", "--m4", "--realtime", "--panda", str(args.panda.resolve()), "--profile", "B",
           "--seed", "22", "--budget-s", "16", "--audit", str(base/"audit")]
    with subprocess.Popen(cmd, cwd=base, stdin=-1, stdout=-1, text=True) as station:
        try:
            record(TargetClient(station.stdout, station.stdin), base)
        finally:
            station.stdin.close()
        if station.wait(timeout=15):
            raise RuntimeError("station failed")
