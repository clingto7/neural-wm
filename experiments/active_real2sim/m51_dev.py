"""Offline developer entry. No station access."""
import json
from pathlib import Path
import sys
import tempfile
import time

import m4_sandbox


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False)


def decide(root, code, packet):
    (root/"program.py").write_text(code)
    save(root/"input.json", packet)
    start = time.monotonic()
    try:
        with tempfile.TemporaryDirectory() as work:
            result = m4_sandbox.execute(work, code, packet)
        save(root/"execution.json", dict(result, wall_s=time.monotonic()-start))
        if result["status"]:
            raise ValueError("sandbox program failed")
        plan = json.loads(result["stdout"])
        if not all(plan[k] for k in ("hypothesis", "preview")) or not isinstance(plan["parameters"], dict):
            raise ValueError("missing rationale")
        cmd = plan["command"]
        if (set(cmd) != {"op", "level", "points"} or cmd["op"] != "trajectory"
                or cmd["level"] not in ("L0", "L1") or not isinstance(cmd["points"], list)
                or not 1 <= len(cmd["points"]) <= 32):
            raise ValueError("expected trajectory")
        for point in cmd["points"]:
            if (set(point) != {"frame", "target"} or type(point["frame"]) is not int
                    or not isinstance(point["target"], list) or len(point["target"]) != 7
                    or any(type(x) not in (int, float) for x in point["target"])):
                raise ValueError("invalid point")
        save(root/"plan.json", plan)
        return cmd
    except Exception as exc:
        save(root/"failure.json", str(exc))
        raise


if __name__ == "__main__":
    program, out = map(Path, sys.argv[1:])
    out.mkdir(mode=0o700)
    decide(out, program.read_text(), json.loads(Path(__file__).with_name("scene.json").read_text()))
