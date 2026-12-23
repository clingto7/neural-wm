"""Fit visual BC, then aggregate labels from its own simulated recovery states."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import shutil

import numpy as np

from m4_package import freeze
from m4_rgb_actor import encode
from m4_student import decide
from m4_stroke import commands
from m4_teacher import Expert, relative
from m4_vision import Vision
from m4_world import World, digest


def package(out, boxes, weights):
    out.mkdir()
    src = out/"actor"
    src.mkdir()
    here = Path(__file__).parent
    for name in ("target_client.py","m4_rgb_actor.py","m4_stroke.py","m4_student.py"):
        shutil.copyfile(here/name, src/("policy.py" if name=="m4_student.py" else name))
    (src/"weights").write_text(json.dumps(weights,allow_nan=False))
    (src/"world").write_text(json.dumps(boxes,allow_nan=False))
    cfg = dict(entry="policy.py", dependencies=dict(numpy=np.__version__),
               permissions=["L1"], feedback="closed_loop", agent=None)
    (src/"policy.json").write_text(json.dumps(cfg))
    tag = freeze(src,out/"actor.zip")
    (out/"result.json").write_text(json.dumps(dict(actor=tag)))
    return tag


def label(expert, world, goal):
    x,y,z,q,i,j,k = world.data.qpos[7:]
    start = [x,y,np.arctan2(2*(q*k+i*j),1-2*(j*j+k*k))]
    # A forward expert has no reversal command. Stop for short or adverse strokes.
    stop = relative(start,goal)[1] < .055
    return start, stop, np.zeros(3) if stop else expert.predict(start,goal)


def train(path,teacher,out,seed,n,recoveries):
    out.mkdir()
    expert = Expert(teacher)
    rng = np.random.default_rng(seed)
    train_features, additions, log = [], [], []
    with closing(World(path)) as world, Vision(world,randomize=True) as vision:
        boxes = world.saved["world"]["boxes_m"]
        def sample(goal, stage):
            frame = vision.capture(goal,"native","region")
            pose, features = encode(frame["top"],boxes)
            actual, stop, y = label(expert,world,goal)
            row = [*features,int(stop),*y]
            log.append(dict(stage=stage,time_s=frame["top"]["time_s"],estimated_pose=actual,
                            goal=goal,visual_pose=pose,label=row))
            return pose, features, row
        for i in range(n+recoveries):
            vision.reset([seed,i])
            world.reset([*rng.uniform(-.025,.025,2),0.])
            goal = [*rng.uniform([-.05,.11],[.05,.16]),0.]
            if i < n:
                _,_,row = sample(goal,"bc")
                train_features.append(row)
                continue
            pose,features,row = sample(goal,"dagger-start")
            additions.append(row)
            a = decide(train_features,features)
            if a is None:
                continue
            log[-1]["student_action"] = a.tolist()
            for command in commands(pose,a):
                if not world.execute(command).get("ok"):
                    raise RuntimeError("recovery collection failed")
            _,_,row = sample(goal,"dagger-recovery")
            additions.append(row)
    result = dict(teacher=digest(teacher), world=digest(path/"manifest.json"),
                  seed=seed, n=n, recoveries=recoveries,
                  corrections=sum(r["stage"]=="dagger-recovery" and not r["label"][2] for r in log),
                  bc=package(out/"bc", boxes, train_features),
                  dagger=package(out/"dagger", boxes, train_features+additions))
    (out/"trace.json").write_text(json.dumps(log,allow_nan=False))
    (out/"run.json").write_text(json.dumps(result,allow_nan=False,indent=2))
    print(result)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("teacher",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--seed",type=int,default=610)
    p.add_argument("--n",type=int,default=96)
    p.add_argument("--recoveries",type=int,default=24)
    train(**vars(p.parse_args()))
