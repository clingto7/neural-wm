"""Audit common setup and compare reached object locations by decision index."""
import json
from pathlib import Path
import sys

import numpy as np

from m4_eval import evaluate
from m4_package import digest


def read(root):
    report = json.loads((root/"evaluation.json").read_text())
    sha = report.pop("audit_sha256")
    if sha != digest(root/"audit"):
        raise ValueError("audit digest")
    with (root/"audit").open() as f:
        rows = [json.loads(x) for x in f if '"lifecycle"' in x]
    if report != evaluate(rows):
        raise ValueError("score mismatch")
    records = [r["lifecycle"] for r in rows]
    session = records[0]
    engine = session.pop("contact_engine","mujoco")
    if engine != {"bullet":"pybullet","mujoco":"mujoco"}[root.name]:
        raise ValueError("engine")
    fixed = [session]
    trajectory = {}
    for r in records:
        if r["event"] in ("reset","freeze","snapshot","deploy"):
            fixed.append({k:v for k,v in r.items() if k not in ("wall_s","frame","time_s")})
        if r["event"] in ("trajectory_end","end_attempt"):
            trajectory.setdefault(r["case"],[]).append(r["object_xyz_m"][:2])
    return fixed, trajectory, report


def compare(path):
    a,x,m = read(path/"mujoco")
    b,y,p = read(path/"bullet")
    if a != b:
        raise ValueError("unmatched fixtures or packages")
    for i,(l,r) in enumerate(zip(m["cases"],p["cases"],strict=True)):
        print(i, [[(k["reason"],k["score"]) for k in group] for group in (l,r)])
        if i in x and i in y and len(x[i])==len(y[i]):
            print("mm", np.round(1000*np.linalg.norm(np.subtract(x[i],y[i]),axis=1),2))
        else:
            print("unpaired trajectory")


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
