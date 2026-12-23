"""Private offline scoring of M4 T-block sessions, including omitted cases."""
import argparse
import json
from pathlib import Path

import numpy as np

from m24_audit import checked, score
from geometry import Solid
from m4_tasks import brief, initial_xy, targets


def overlap(task, row, goal, shape=None):
    # Rotate and translate both footprints into the legacy scorer's goal frame.
    x, y, angle = goal
    c, s = np.cos(angle/2), np.sin(angle/2)
    w, i, j, k = row["object_quat_wxyz"]
    a, b, z = row["object_xyz_m"]
    q = [w*c+k*s, i*c+j*s, j*c-i*s, k*c-w*s]
    p = [(a-x)*np.cos(angle)+(b-y)*np.sin(angle),
         .12-(a-x)*np.sin(angle)+(b-y)*np.cos(angle), z]
    return score(task, dict(object_xyz_m=p, object_quat_wxyz=q), shape)


def evaluate(records):
    rows = (r["lifecycle"] for r in records if "lifecycle" in r)
    session = next(rows)
    if session["event"] != "session" or session["fixture"] != "m4.1":
        raise ValueError("not an M4 audit")
    task, seed, n = session["task"], session["seed"], session["cases"]
    shape = Solid(*session["asset"]["shape"]) if "asset" in session else None
    goals = targets(task, seed, n)
    results = [[] for _ in goals]
    frozen = active = pending = None
    ended = False
    attempts = 0
    for row in rows:
        event = row["event"]
        if ended:
            raise ValueError("trailing events")
        if event == "freeze":
            if frozen is not None:
                raise ValueError("repeated freeze")
            frozen = row["binding"]
        elif event == "reset":
            if active or pending or not frozen:
                raise ValueError("unexpected reset")
            idx, trial = row["case"], row["trial"]
            if (not 0 <= idx < n or trial != len(results[idx])+1 or trial > session["k"]
                    or (attempts < n and idx != attempts)
                    or goals[idx] != row["goal"]
                    or initial_xy(seed, idx, trial).tolist() != row["xy_m"]):
                raise ValueError("case sequence mismatch")
            pending = row
        elif event == "deploy":
            attempts += 1
            if (not pending or (trial == 1 and frozen != row["binding"])
                    or (row["case"], row["trial"], row["attempt"]) != (idx, trial, attempts)):
                raise ValueError("deployment mismatch")
            pending = None
            active = dict(case=idx, trial=trial, binding=row["binding"], reason="incomplete",
                          score=None, success=False)
            results[idx].append(active)
        elif event == "end_attempt":
            if not active or (row["case"], row["trial"], row["attempt"]) != (idx, trial, attempts):
                raise ValueError("attempt mismatch")
            value = overlap(task, row, goals[idx], shape)
            active.update(reason=row["reason"], score=value, time_s=row["time_s"],
                          success=row["reason"] == "stopped" and value >= brief(task)["threshold"]-1e-12)
            active = None
        elif event == "session_end":
            ended = True
    return dict(cases=results, k=session["k"], session_end=ended,
                first_success_rate=sum(bool(r) and r[0]["success"] for r in results)/n,
                success_at_k=sum(any(a["success"] for a in r) for r in results)/n,
                missing_first=sum(not r for r in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()
    print(json.dumps(evaluate(map(json.loads, checked(args.audit, args.sha256).splitlines())),
                     allow_nan=False))
