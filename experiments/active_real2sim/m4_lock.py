"""Private evaluator. Bind a clean method revision and protocol before sampling a suite."""
import argparse
import hashlib
import json
from pathlib import Path
import secrets
import subprocess

import numpy as np

from m4_suite import build, select
from m4_package import digest
from m4_tasks import brief


def revision():
    root = Path(__file__).resolve().parent
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=root,text=True).strip()
    if git("status","--porcelain"):
        raise ValueError("dirty method checkout")
    return git("rev-parse","HEAD")


def protocol(rev,panda,primary,baselines):
    methods = [primary,*baselines]
    if not baselines or len(set(methods)) != len(methods) or not all(s.strip() for s in methods):
        raise ValueError("distinct methods required")
    return dict(revision=rev,panda_sha256=digest(panda),numpy=np.__version__,
                primary=primary,baselines=baselines,version="m4-suite-1",
                profile="B",cases=3,k=2,budget_s=16.,unseen=2,
                entries=[4,5],tasks={t:brief(t) for t in ("pose","region")})


def write(path, data):
    raw = json.dumps(data,sort_keys=True,allow_nan=False).encode()
    with path.open("xb") as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def lock(root,plan):
    root.mkdir(mode=0o700)
    plan_sha = write(root/"plan",plan)
    suite = build(secrets.randbits(128),**{k:plan[k] for k in ("cases","k","budget_s","unseen")})
    suite_sha = write(root/"fixture",suite)
    return write(root/"receipt",dict(plan=plan_sha,fixture=suite_sha))


def verify(root,receipt_sha,plan):
    if digest(root/"receipt") != receipt_sha:
        raise ValueError("receipt mismatch")
    receipt = json.loads((root/"receipt").read_bytes())
    if (digest(root/"plan") != receipt["plan"] or json.loads((root/"plan").read_bytes()) != plan):
        raise ValueError("plan mismatch")
    for entry in plan["entries"]:
        suite,obj = select(root/"fixture",receipt["fixture"],entry,"pose")
        if obj["group"] != "unseen" or any(suite[k]!=plan[k] for k in suite.keys()-{"objects","seed"}):
            raise ValueError("suite mismatch")
    return receipt["fixture"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("panda",type=Path)
    p.add_argument("primary")
    p.add_argument("baselines",nargs="+")
    p.add_argument("--verify")
    a = p.parse_args()
    plan = protocol(revision(),a.panda,a.primary,a.baselines)
    print(verify(a.root,a.verify,plan) if a.verify else lock(a.root,plan))
