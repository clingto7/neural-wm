"""Local public-pipe check. Only the evaluator launches the M5 station."""
import json
import os
from pathlib import Path
import subprocess
import sys


def check(out, deadline):
    out.mkdir()
    station = [sys.executable, "-B", str(Path("m5_station.py").resolve()), "--version", "m5.1",
               "--profile", "B", "--split", "dev", "--seed", "24",
               "--panda", os.environ["M4_PANDA"], "--audit", str(out / "station.audit")]
    method = [sys.executable, "-B", str(Path("m51_safety.py").resolve()), str(out), "78", str(deadline)]
    with (out / "station.log").open("x") as log, (out / "method.log").open("x") as errors:
        with subprocess.Popen(station, cwd=out, stdin=-1, stdout=-1, stderr=log) as proc:
            try:
                subprocess.run(method, cwd=out, stdin=proc.stdout, stdout=proc.stdin, stderr=errors,
                               timeout=60, check=True)
            finally:
                proc.stdin.close()
                proc.stdout.read()
    if proc.returncode:
        raise RuntimeError("station failed")
    result = json.loads((out / "result.json").read_text())
    print(result)
    actions = result["actions"]
    if deadline < 500:
        if actions or result["frame"] != 0:
            raise RuntimeError("unexpected motion")
    elif (len(actions) != 1 or not actions[0]["reply"].get("ok")
          or actions[0]["reply"]["through"] != 500 or result["frame"] != 500):
        raise RuntimeError("motion failed")
    return actions


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir()
    if check(root / "first", 500) != check(root / "repeat", 500):
        raise RuntimeError("non-repeatable")
    check(root / "short", 499)
