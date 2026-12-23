"""Reproduce a teacher action, record only student-compatible sensors and labels."""
import argparse
import json
from pathlib import Path

import numpy as np

from m4_cousins import apply
from m4_stroke import commands
from m4_teacher import Expert
from m4_world import World, digest


def demonstrate(path, out, run, index):
    with (run/"expert.jsonl").open() as stream:
        row = json.loads(next(line for n,line in enumerate(stream) if n==index))
    if not row["ok"]:
        raise ValueError("unsuccessful execution")
    expert = Expert(run/"expert.npz")
    action = expert.predict(row["start"],row["goal"])
    np.testing.assert_array_equal(action,row["action"])
    summary = json.loads((run/"summary.json").read_text())
    if (digest(run/"expert.npz") != summary["expert_sha256"]
            or digest(path/"manifest.json") != summary["manifest_sha256"]):
        raise ValueError("world or teacher version mismatch")
    w = World(path)
    try:
        apply(w.model,row["values"])
        w.reset(row["start"])
        with out.open("x") as f:
            def save(kind, **fields):
                print(json.dumps(dict(kind=kind,**fields), allow_nan=False), file=f)
            def capture(t,*_):
                if round(t*1000)%100==0:
                    save("observation",packet=w.observe())
            capture(0.)
            save("label",goal=row["goal"],action=action.tolist(),
                 trajectories=commands(row["start"],action))
            for req in commands(row["start"],action):
                if not w.execute(req,record=capture).get("ok"):
                    raise RuntimeError("episode budget")
            x,y,z,q,i,j,k = w.data.qpos[7:]
            np.testing.assert_allclose([x,y,np.arctan2(2*(q*k+i*j),1-2*(j*j+k*k))],
                                       row["final"],atol=1e-10)
    finally:
        w.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("--index",type=int,default=0)
    demonstrate(**vars(p.parse_args()))
