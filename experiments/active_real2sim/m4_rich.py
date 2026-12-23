"""Fresh development split. M32 native proxy training, complete Panda evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from m4_ablation import LABELS, MODES, digest, frozen, jobs, metrics, save, tests
from m4_ablation_check import compare
from m4_cousins import apply
from m4_stroke import commands
from m4_teacher import Expert, execute, fit, init_worker, reward
from m4_world import World


def grid():
    # Keep lateral and contact partially opposed to avoid excessive rotation.
    return np.array([[x, -x+d, f] for x in (-.36,-.18,0,.18,.36)
                     for d in (-.16,-.08,0,.08,.16)
                     for f in (-.4,0,.4,.8)])


def init_proxy(saved):
    global model
    from m4_replay import model as make
    model = make(saved)


def simulate(row):
    """Approximate stroke from 100 ms before contact approach through 350 ms of lift."""
    apply(model,row["values"])
    d = mj.MjData(model)
    if row["start"][2] != 0:
        raise ValueError("upright training starts only")
    d.qpos[:2] = row["start"][:2]
    down, push = commands(row["start"],row["action"])
    start = np.array(down["waypoints"][-1]["target"])
    end = np.array(push["waypoints"][0]["target"])
    dt = model.opt.timestep
    velocity = (end-start)/1.9
    for i in range(-50,1125):
        d.qpos[-3:] = start+velocity*min(max(i*dt,0),1.9)
        d.qvel[-3:] = velocity if 0 <= i < 950 else 0
        if i >= 950:
            d.qpos[-1] += .161*(i*dt-1.9)/1.35
            d.qvel[-1] = .161/1.35
        mj.mj_step(model,d)
    if any(w.number for w in d.warning):
        raise RuntimeError("proxy warning")
    w,x,y,z = d.qpos[3:7]
    final = [*d.qpos[:2],np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))]
    return dict(row,ok=True,final=final,reward=reward(row["goal"],final))


def run(path, base, fixed, active, seed=2011, count=24):
    saved = World(path).saved
    choices = grid()
    summaries = {}
    base.mkdir()
    with ProcessPoolExecutor(2,initializer=init_proxy,initargs=(saved,)) as pool:
        for label in LABELS:
            source = fixed if label == "fixed" else active
            data = frozen(source,label)
            if any(saved["world"][k] != data["world"][k] for k in ("boxes_m","origin_m")):
                raise ValueError("geometry differs")
            out = base/("ab-"+label)
            out.mkdir()
            summary = dict(source=digest(source/"frozen.json"),world=digest(path/"manifest.json"),
                           label=label,seed=seed,actions=len(choices),count=count,results={},
                           training="native M32 proxy",evaluation="full Panda")
            for mode in MODES:
                t = perf_counter()
                rows = jobs(path,mode,seed,data["beliefs"],np.tile(choices,(2,1)))
                train = list(pool.map(simulate,rows,chunksize=4))
                save(out/(mode+".json"),train)
                file = out/(mode+".npz")
                fit(train,file)
                summary["results"][mode] = dict(sha256=digest(file),train_s=perf_counter()-t,
                                                failed_training=sum(not r["ok"] for r in train))
                print(label,mode,"frozen",flush=True)
            summaries[label] = summary
    held = tests(path,seed+1,count)
    t = perf_counter()
    cache = {}
    with ProcessPoolExecutor(2,initializer=init_worker,initargs=(path,)) as pool:
        for label,summary in summaries.items():
            out = base/("ab-"+label)
            for mode in MODES:
                expert = Expert(out/(mode+".npz"))
                keys = [(i,tuple(expert.predict(r["start"],r["goal"]))) for i,r in enumerate(held)]
                missing = [k for k in keys if k not in cache]
                inputs = [dict(held[i],action=list(a)) for i,a in missing]
                cache.update(zip(missing,pool.map(execute,inputs),strict=True))
                rows = [cache[k] for k in keys]
                save(out/(mode+"-evaluation.json"),rows)
                summary["results"][mode].update(metrics(rows))
                print(label,mode,"tested",flush=True)
            save(out/"summary.json",summary)
    save(base/"cost.json",dict(wall_eval_s=perf_counter()-t,unique=len(cache)))
    save(base/"comparison.json",compare(base,fixed,active))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("path","base","fixed","active"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
