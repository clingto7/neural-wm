"""Local evaluator. Only this process sees station seed and final contact audit."""
import json
import os
from pathlib import Path
import subprocess
import sys


def run(root, goal):
    folder = root/goal
    folder.mkdir()
    audit = folder/"station.audit"
    station = [sys.executable, "-B", str(Path("m5_station.py").resolve()),
               "--version", "m5.1", "--profile", "B", "--split", "dev", "--seed", "24",
               "--panda", os.environ["M4_PANDA"], "--audit", str(audit)]
    method = [sys.executable, "-B", str(Path("m51_search.py").resolve()), goal]
    with (folder/"station.log").open("x") as log, (folder/"method.log").open("x") as errors:
        with subprocess.Popen(station, cwd=folder, stdin=-1, stdout=-1, stderr=log) as proc:
            try:
                subprocess.run(method, cwd=folder, stdin=proc.stdout, stdout=proc.stdin,
                               stderr=errors, env=dict(os.environ, TMPDIR=str(folder)),
                               check=True, timeout=300)
            finally:
                proc.stdin.close()
                proc.stdout.read()
        if proc.returncode:
            raise RuntimeError("station failed")
    events = [json.loads(line).get("lifecycle", {}) for line in audit.read_text().splitlines()]
    end, = [e for e in events if e.get("event") == "end_exploration"]
    result = json.loads((folder/"result.json").read_text())
    rows = result.pop("rows")
    directions = set()
    for row in rows:
        a = row["actions"]
        delta = [round(x-y, 5) for x, y in zip(a[-1]["points"][-1]["target"][:2],
                                                a[0]["points"][0]["target"][:2])]
        print(delta, row.get("failure"), row.get("sensitivity"), row.get("disagreement"))
        if not row.get("failure"):
            directions.add(tuple((v > 0)-(v < 0) for v in delta))
    print(goal, end["contact_ticks"], end["frame"], result, flush=True)
    return len(directions) >= 2 and end["contact_ticks"] > 0 and "gain_m" in result


def compare(root, goals):
    checks = [run(root, g) for g in (goals or
              ["sensitivity", "disagreement", "fixed", "random"])]
    if not all(checks):
        sys.exit("need two feasible directions and actual contact with new observations")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir()
    compare(root, sys.argv[2:])
