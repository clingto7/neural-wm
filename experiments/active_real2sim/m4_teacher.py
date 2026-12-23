"""One-step goal-conditioned fitted Q for a complete Panda stroke."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import time

import numpy as np

from m4_cousins import Cousins, apply
from m4_stroke import commands
from m4_world import World, digest


def relative(start, end):
    x,y,a = start
    dx,dy,t = np.asarray(end)-start
    c,s = np.cos(a), np.sin(a)
    return np.array([c*dx+s*dy, -s*dx+c*dy, np.arctan2(np.sin(t), np.cos(t))])


def reward(goal, final):
    delta = relative(goal, final)
    return -float(np.sum((delta/[.05,.05,.35])**2))


class Expert:
    """Linear action-values on pairwise goal features; no world needed at inference."""
    def __init__(self, path):
        with np.load(path,allow_pickle=False) as data:
            self.actions = data["actions"]
            self.weights = data["weights"]

    def predict(self, xy_yaw, goal):
        g = relative(xy_yaw,goal)/[.05,.05,.35]
        return self.actions[np.argmax(self.weights@np.r_[1.,g,g@g])].copy()


def features(start, goals):
    relative_goals = np.array([relative(start,g) for g in goals])/[.05,.05,.35]
    return np.column_stack((np.ones(len(goals)),relative_goals,
                            np.sum(relative_goals**2,axis=1)))


def fit(rows, path):
    # Relabel every transition with the same set of training goals. A terminal
    # stroke has no bootstrapped return. One least-squares head per action.
    goals = [r["goal"] for r in rows]
    valid = [r for r in rows if r["ok"]]
    if not valid:
        raise ValueError("no valid episodes")
    actions = np.unique([r["action"] for r in valid],axis=0)
    weights = []
    for action in actions:
        xs, ys = [], []
        for r in rows:
            if not np.array_equal(action,r["action"]):
                continue
            xs.extend(features(r["start"],goals))
            ys.extend(reward(g,r["final"]) if r["ok"] else -100. for g in goals)
        weights.append(np.linalg.lstsq(xs,ys,rcond=None)[0])
    np.savez(path,actions=actions,weights=np.asarray(weights))


def learning_curve(rows, out):
    """Fit action subsets against relabelled training goals only, no test selection."""
    records = []
    for end in sorted({min(len(rows), n) for n in (16,32,64,len(rows))}):
        if not any(r["ok"] for r in rows[:end]):
            continue
        path = out/f"step-{end}.npz"
        fit(rows[:end], path)
        expert = Expert(path)
        X = np.array([features(r["start"],[r["goal"]])[0] for r in rows[:end]])
        records.append(dict(episodes=end, actions=len(expert.actions),
                            mean_predicted_train_value=float((X@expert.weights.T).max(1).mean()),
                            behavior_mean_reward=float(np.mean([r["reward"] for r in rows[:end]]))))
    (out/"curve.json").write_text(json.dumps(records,indent=2,allow_nan=False))


def init_worker(path):
    global world
    world = World(path)


def execute(row):
    apply(world.model,row["values"])
    world.reset(row["start"])
    try:
        for req in commands(row["start"],row["action"]):
            if not world.execute(req).get("ok"):
                raise RuntimeError("budget")
    except (ValueError,RuntimeError) as exc:
        return dict(row,ok=False,error=str(exc),reward=-100.)
    x,y,z,w,i,j,k = world.data.qpos[7:]
    a = np.arctan2(2*(w*k+i*j),1-2*(j*j+k*k))
    final = [x,y,a]
    return dict(row,ok=True,final=final,reward=reward(row["goal"],final))


def episodes(path, seed, count, mode):
    with closing(Cousins(path,2,mode,seed=seed)) as c:
        for i in range(count):
            if i and i%2==0:
                c.reset()
            m = c.metadata[i%2]
            yield dict(start=m["initial_xy_m"]+[0.],goal=m["goal"],values=m["values"],key=m["seed"])


def train(path,out,seed,n,test,workers):
    if min(n,test,workers) < 1 or n < 3:
        raise ValueError("need at least three actions, positive test count and workers")
    out.mkdir()
    t = time.perf_counter()
    rng = np.random.default_rng(seed)
    actions = rng.uniform([-0.5,-.75,-.9],[.5,.75,.9],size=(n,3))
    rows = [dict(r,action=a.tolist()) for r,a in zip(episodes(path,seed,n*2,"perturbed"),
                                                      np.tile(actions,(2,1)))]
    with ProcessPoolExecutor(workers,initializer=init_worker,initargs=(path,)) as pool:
        def collect(name, jobs):
            data = []
            with (out/(name+".jsonl")).open("x") as f:
                for r in pool.map(execute,jobs):
                    data.append(r)
                    print(json.dumps(r,allow_nan=False),file=f,flush=True)
            return data
        train_rows = collect("train",rows)
        fit(train_rows,out/"expert.npz")
        learning_curve(train_rows,out)
        policy = Expert(out/"expert.npz")
        held = list(episodes(path,seed+1,test,"single"))
        results = dict(idle=[dict(r,ok=True,final=r["start"],reward=reward(r["goal"],r["start"])) for r in held])
        results["random"] = collect("random",[dict(r,action=actions[rng.integers(n)].tolist()) for r in held])
        results["expert"] = collect("expert",[dict(r,action=policy.predict(r["start"],r["goal"]).tolist()) for r in held])
    summary = dict(seed=seed,n=n,test=test,workers=workers,train_failures=sum(not r["ok"] for r in train_rows),
                   wall_s=time.perf_counter()-t,manifest_sha256=digest(path/"manifest.json"),
                   expert_sha256=digest(out/"expert.npz"))
    for name,rows in results.items():
        errors = np.array([relative(r["goal"],r["final"]) for r in rows if r["ok"]]).reshape(-1,3)
        summary[name] = dict(mean_reward=np.mean([r["reward"] for r in rows]),
                             failures=len(rows)-len(errors),
                             mean_xy_mm=1000*np.linalg.norm(errors[:,:2],axis=1).mean() if len(errors) else None,
                             mean_angle_deg=np.rad2deg(np.abs(errors[:,2])).mean() if len(errors) else None,
                             within_30mm_15deg=int(np.sum((np.linalg.norm(errors[:,:2],axis=1)<=.03)&
                                                          (np.abs(errors[:,2])<=np.deg2rad(15)))))
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--seed",type=int,default=142)
    p.add_argument("--n", type=int,default=64)
    p.add_argument("--test", type=int,default=32)
    p.add_argument("--workers", type=int,default=2)
    train(**vars(p.parse_args()))
