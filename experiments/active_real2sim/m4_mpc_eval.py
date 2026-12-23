"""Private post-run development comparison. No online scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
from m4_eval import evaluate
from m4_package import digest


def recheck(base):
    """Independently replay selected public commands with the complete estimated arm."""
    from m4_world import World
    world = World(base/"estimate")
    results = []
    try:
        for i in (1, 2):
            with (base/f"p{i}"/"actions").open() as stream:
                for record in map(json.loads, stream):
                    action = record["action"]
                    if action["op"] != "trajectory":
                        continue
                    action.pop("latest", None)
                    start = record["diagnostics"]["state"]
                    world.reset(start)
                    if not world.execute(action, settle=True)["ok"]:
                        raise RuntimeError("full arm rollout did not finish")
                    q = world.data.qpos
                    w,x,y,z = q[10:14]
                    results.append(dict(pushes=i, attempt=record["attempt"], start=start,
                                        estimated_end=[*q[7:9],np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))]))
    finally:
        world.close()
    return results


def compare(base):
    summary, starts = {}, None
    for pushes in (0, 1, 2):
        root = base/f"p{pushes}"
        tag = digest(root/"package.zip")
        if tag != (root/"digest").read_text().strip():
            raise ValueError("archive changed")
        with (root/"audit").open() as f:
            records = [json.loads(line) for line in f if line.startswith('{"lifecycle"')]
        result = evaluate(records)
        if not result["session_end"] or result["missing_first"]:
            raise ValueError("incomplete trial")
        events = [r["lifecycle"] for r in records]
        reset = [(e["xy_m"],e["goal"]) for e in events if e["event"] == "reset"]
        if starts is not None and starts != reset:
            raise ValueError("unpaired starts or goals")
        starts = reset
        with (root/"actions").open() as f:
            actions = list(map(json.loads, f))
        cases = []
        for i, attempts in enumerate(result["cases"]):
            trial, = attempts
            if trial["binding"]["policy"] != tag:
                raise ValueError("unbound archive")
            clock, = [e for e in events if e.get("case") == i and e["event"] == "clock"]
            segments = [e["tool_object_contact_s"] for e in events
                        if e.get("case") == i and e["event"] == "trajectory_end"]
            plans = [e["diagnostics"] for e in actions if e["attempt"] == i+1 and "diagnostics" in e]
            cases.append(dict(overlap=trial["score"], reason=trial["reason"], seconds=trial["time_s"],
                              peak_lag_s=clock["peak_lag_s"],
                              contact_s=np.diff([0.,*segments]).tolist(),
                              plan_s=[r["planning_s"] for r in plans],
                              frames=[round(10*r["time_s"]) for r in plans]))
        summary[pushes] = dict(task=events[0]["task"],cases=cases, first_success_rate=result["first_success_rate"],
                               mean_overlap=float(np.mean([c["overlap"] for c in cases])),
                               audit=digest(root/"audit"))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", action="store_true")
    args = parser.parse_args()
    print(json.dumps(recheck(args.out) if args.arm else compare(args.out), indent=2, allow_nan=False))
