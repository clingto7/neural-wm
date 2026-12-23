"""Small paired M4 development ablation. No method is evaluated on private station state."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from m32 import validate
from m4_cousins import Cousins, MODES
from m4_teacher import Expert, execute, fit, init_worker, relative
from m4_world import digest, World


LABELS = ("initial", "fixed", "active")


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    with path.open("x") as f:
        json.dump(data,f,allow_nan=False)


def frozen(path, label):
    data = read(path/"frozen.json")
    beliefs = data["beliefs"]
    if label not in LABELS:
        raise ValueError("invalid probe arm")
    if len(data["inputs"]) != 2 or not np.isclose(data["inputs"][1]["times_s"][-1],14.6):
        raise ValueError("unexpected exploration budget")
    if label == "initial":
        # Reconstruct the dc9b3cc m4_probe.starts control without importing JAX.
        params = [(0.,0.,.4,.45),(-.02,.025,.25,.6),(.015,-.03,.58,.3)]
        keys = ["com_x","com_y","table_friction","tool_friction"]
        for belief,values in zip(beliefs,params,strict=True):
            if belief["opened"] != keys:
                raise ValueError("unexpected calibration fields")
            belief["values"].update(zip(keys,values,strict=True))
    else:
        record = read(path/"one"/"choice.json")
        if record.get("fixed",False) != (label == "fixed"):
            raise ValueError("unexpected probe mode")
        choice = record["selected"]
        if label == "fixed" and choice["y_m"] != .042:
            raise ValueError("fixed arm must use 42 mm")
    return data


def jobs(path, mode, seed, beliefs, actions):
    with closing(Cousins(path,2,mode,beliefs[1:],seed=seed)) as c:
        c.beliefs = [validate(copy.deepcopy(b)) for b in beliefs]
        for i,a in enumerate(actions):
            if i%2 == 0:
                c.reset()
            m = c.metadata[i%2]
            yield dict(start=m["initial_xy_m"]+[0.],goal=m["goal"],values=m["values"],
                       key=m["seed"],hypothesis=m["hypothesis"],action=a.tolist())


def tests(path, seed, count):
    # Independent surrogate distribution; not a calibrated posterior or reference truth.
    b = World(path).saved["belief"]
    rng = np.random.default_rng(seed)
    held = []
    for _ in range(count):
        v = dict(b["values"])
        v.update(com_x=rng.uniform(-.015,.015),com_y=rng.uniform(-.025,.025),
                 table_friction=rng.uniform(.25,.55),tool_friction=rng.uniform(.3,.6))
        held.append(dict(start=[*rng.uniform(-.025,.025,2),0.],
                         goal=rng.uniform([-.05,.11,-.35],[.05,.16,.35]).tolist(),values=v))
    return held


def metrics(rows):
    err = np.array([relative(r["goal"],r["final"]) for r in rows if r["ok"]]).reshape(-1,3)
    xy = np.linalg.norm(err[:,:2],axis=1)*1000
    yaw = np.abs(np.rad2deg(err[:,2]))
    return dict(mean_reward=np.mean([r["reward"] for r in rows]),failed=len(rows)-len(err),
                xy_mm=xy.mean() if len(err) else None,yaw_deg=yaw.mean() if len(err) else None,
                within_30mm_15deg=int(np.sum((xy<=30)&(yaw<=15))))


def arm(path, source, out, label, seed=1901, actions=16, count=12):
    data = frozen(source,label)
    saved = World(path).saved
    if any(saved["world"][k] != data["world"][k] for k in ("boxes_m","origin_m")):
        raise ValueError("geometry differs")
    out.mkdir()
    choices = np.random.default_rng(seed).uniform([-.5,-.75,-.9],[.5,.75,.9],size=(actions,3))
    summary = dict(source=digest(source/"frozen.json"),world=digest(path/"manifest.json"),
                   label=label,seed=seed,actions=actions,count=count,results={})
    with ProcessPoolExecutor(2,initializer=init_worker,initargs=(path,)) as pool:
        for mode in MODES:
            t = perf_counter()
            train = list(pool.map(execute,jobs(path,mode,seed,data["beliefs"],np.tile(choices,(2,1)))))
            save(out/(mode+".json"),train)
            file = out/(mode+".npz")
            fit(train,file)
            summary["results"][mode] = dict(sha256=digest(file),train_s=perf_counter()-t,
                                            failed_training=sum(not r["ok"] for r in train))
            print(label,mode,"frozen",flush=True)
        for mode in MODES:
            expert = Expert(out/(mode+".npz"))
            held = tests(path,seed+1,count)
            for r in held:
                r["action"] = expert.predict(r["start"],r["goal"]).tolist()
            rows = list(pool.map(execute,held))
            save(out/(mode+"-evaluation.json"),rows)
            summary["results"][mode].update(metrics(rows))
    save(out/"summary.json",summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("label",choices=LABELS)
    arm(**vars(p.parse_args()))
