"""One-stroke goal-conditioned program. Freeze commands before target execution."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from belief import PRIOR
from protocol import START, commands
from stability import DENSE

CASES = 12
BANK = tuple((x/1000, y/1000, t) for x in (0,20,-20,40,-40,60,-60)
             for y in (10,30,50) for t in (80,112))
# Generate reachable reference goals on a separate, fixed synthetic T.
REFERENCE = ((0,.015,98),(0,.045,90),(.028,.035,94),(-.028,.035,94),
             (.052,.026,102),(-.052,.026,102))
MODES = ("nominal","symmetric","active")
TOL = np.array([15.,10.])


def planar(q):
    x,y,_,w,i,j,k = q
    return np.array([1000*x,1000*y,np.degrees(np.arctan2(2*(w*k+i*j),1-2*(j*j+k*k)))])


def error(pose, goal):
    d = np.asarray(pose)-goal
    return np.array([np.linalg.norm(d[:2]),abs((d[2]+180)%360-180)])


def select(predictions, goal):
    if len(predictions)!=len(BANK) or not np.isfinite(predictions).all():
        raise ValueError("invalid action bank")
    return int(np.argmin([np.sum((error(p,goal)/TOL)**2) for p in predictions]))


def models(paths):
    active, = [p for p in paths if p["mode"]=="active"]
    symmetric, = [p for p in paths if p["mode"]=="uniform" and
                  [s["action"] for s in p["steps"]]==[0,1,2]]
    return (PRIOR,DENSE[symmetric["steps"][-1]["winner"]],
            DENSE[active["steps"][-1]["winner"]])


def plan(fits, out):
    from replay import Estimate
    sim = Estimate()
    goals = [planar(sim.forecast(commands(START,a),np.array([.33,0.,0.]))[-1])
             for a in REFERENCE]

    @lru_cache(None)
    def predict(pose, theta):
        engine = sim.at_pose(np.asarray(pose))
        return [planar(engine.forecast(commands(START,a),theta)[-1]) for a in BANK]

    rows = list(map(json.loads,fits.read_text().splitlines()))
    if [r["case"] for r in rows]!=list(range(CASES)):
        raise ValueError("expected complete m05-budget-v2 fits")
    out.mkdir(exist_ok=False)
    with (out/"plans.jsonl").open("x") as f:
        for r in rows:
            for mode,theta in zip(MODES,models(r["paths"])):
                predictions = predict(tuple(r["pose"]),tuple(theta))
                for j, goal in enumerate(goals):
                    idx = select(predictions,goal)
                    row = dict(case=r["case"],mode=mode,task=j,goal=goal.tolist(),
                               command=BANK[idx],prediction=predictions[idx].tolist())
                    print(json.dumps(row,allow_nan=False),file=f)
            print("planned",r["case"],flush=True)


def validate(rows):
    expected = [(i,m,j) for i in range(CASES) for m in MODES for j in range(len(REFERENCE))]
    if [(r["case"],r["mode"],r["task"]) for r in rows]!=expected:
        raise ValueError("incomplete task matrix")
    for r in rows:
        if tuple(r["command"]) not in BANK or r["goal"]!=rows[r["task"]]["goal"]:
            raise ValueError("inconsistent action or goal")


def execute(source,out):
    from target import Target
    rows = list(map(json.loads,(out/"plans.jsonl").read_text().splitlines()))
    validate(rows)
    with (out/"tasks.jsonl").open("x") as f:
        for i in range(CASES):
            x = np.load(source/f"private-{i}.npy")
            target = Target(x[0],com_shift=x[1:])
            try:
                for r in rows:
                    if r["case"]!=i:
                        continue
                    target.reset()
                    _,truth,_ = target._record(tuple(r["command"]))
                    r["actual"] = planar(truth[-1]).tolist()
                    print(json.dumps(r,allow_nan=False),file=f)
            finally:
                target.close()


def summary(out):
    rows = list(map(json.loads,(out/"tasks.jsonl").read_text().splitlines()))
    validate(rows)
    for r in rows[:len(REFERENCE)]:
        print("goal",r["task"],np.round(r["goal"],2))
    for mode in MODES:
        group = [r for r in rows if r["mode"]==mode]
        for field in ("prediction","actual"):
            e = np.stack([error(r[field],r["goal"]) for r in group])
            hits = (e<=TOL).all(axis=1).reshape(CASES,-1)
            print(mode,field,e.mean(axis=0).round(2),hits.sum(),hits.sum(0),hits.sum(1))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("plan","execute","summary"))
    p.add_argument("out",type=Path)
    p.add_argument("--source",type=Path)
    args = p.parse_args()
    if args.stage=="plan":
        plan(args.source/"fits.jsonl",args.out)
    elif args.stage=="execute":
        execute(args.source,args.out)
    else:
        summary(args.out)
