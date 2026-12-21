"""M1.2: calibrated single pushes with multiple known shapes and approaches."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from exploration import branch, DENSE
from protocol import START, FRAMES, commands, load_episode
from push_task import BANK, REFERENCE, PRIOR, TOL, error, planar, select

SHAPES = ("T","L")
SIDES = ("bottom","top","left")
MODES = ("nominal","fixed","active")
PROBES = (("bottom",0.),("top",0.),("left",0.),("top",.035),("left",-.035))


def stroke(side, action):
    x,y,t = action
    return {"bottom":(START, action), "top":((0.,.145),(-x,-y,t)),
            "left":((-.145,0.),(y,-x,t))}[side]


def probe(j):
    side,x = PROBES[j]
    return stroke(side,(x,START[1]+float(np.sqrt(.19**2-x*x)),96))


def capture(root):
    from target import Target
    root.mkdir(exist_ok=False)
    for shape in SHAPES:
        folder = root/shape
        folder.mkdir()
        for i,x in enumerate(((.22,.008,.006),(.36,-.002,.003))):
            np.save(folder/f"private-{i}.npy",x)
            target = Target(x[0],com_shift=x[1:],shape=shape)
            try:
                for j in range(len(PROBES)):
                    start,act = probe(j)
                    target.reset(start)
                    target.execute(act).save(folder/f"{i}-{j}.npz")
            finally:
                target.close()


def identify(sim, folder, shape, i, initial=None):
    from visual import objective, register, TopFace
    from refine import refine
    first = load_episode(folder/f"{i}-0.npz")
    render = TopFace(first,shape)
    pose = refine(first,register(first,shape) if initial is None else initial,render)

    @lru_cache(None)
    def evidence(j):
        start,act = probe(j)
        clip = load_episode(folder/f"{i}-{j}.npz")
        np.testing.assert_allclose(clip.motion.xy[0],start,atol=1e-6)
        np.testing.assert_allclose(clip.motion.command,commands(start,act))
        engine = sim.at_pose(pose,tool=start)
        if hasattr(engine,"with_telemetry"):
            engine.with_telemetry(folder/f"{i}-{j}-arm.npz",clip.motion)
        loss = objective(clip,engine,render)
        return np.array([loss(x) for x in DENSE])

    @lru_cache(None)
    def forecasts(j):
        start,act = probe(j)
        engine = sim.at_pose(pose,tool=start)
        u = commands(start,act)
        return np.stack([engine.forecast(u,x)[FRAMES] for x in DENSE])

    paths = [branch(evidence,forecasts,m,(1,2),shape=shape) for m in MODES[1:]]
    return pose, paths


def predict(sim,pose,side,theta,actions):
    start,_ = stroke(side,actions[0])
    engine = sim.at_pose(pose,tool=start)
    return [planar(engine.forecast(commands(*stroke(side,a)),theta)[-1]) for a in actions]


def plan(root, source=None, *, mesh=False, factory=None, assets=None):
    from replay import Estimate
    assets = root if assets is None else assets
    with (root/"plans.jsonl").open("x") as f:
        for idx,shape in enumerate(SHAPES):
            if source is None:
                obj, initial, folder = shape, None, root/shape
                sim = Estimate(shape=obj) if factory is None else factory(obj)
                goals = {s:predict(sim,np.array([0.,0.,.02,1.,0.,0.,0.]),s,
                                   np.array([.33,0.,0.]),REFERENCE[2:4]) for s in SIDES}
            else:
                from geometry import MeshAsset, Solid
                if mesh:
                    obj = MeshAsset.load(assets/str(idx))
                    initial = np.array([0.,0.,obj.height/2,1.,0.,0.,0.])
                else:
                    asset = json.loads((root/str(idx)/"solid.json").read_text())
                    obj = Solid(**asset["solid"])
                    initial = np.asarray(asset["pose"])
                folder = source/shape
                sim = Estimate(shape=obj) if factory is None else factory(obj)
                goals = json.loads((assets/str(idx)/"goals.json").read_text())
            for i in range(2):
                pose, paths = identify(sim,folder,obj,i,initial)
                tasks = []
                for side in SIDES:
                    for m,mode in enumerate(MODES):
                        theta = PRIOR if not m else DENSE[paths[m-1]["steps"][-1]["winner"]]
                        predictions = predict(sim,pose,side,theta,BANK)
                        for j,goal in enumerate(goals[side]):
                            idx = select(predictions,goal)
                            tasks.append(dict(side=side,mode=mode,goal_id=j,goal=np.asarray(goal).tolist(),
                                              index=idx,prediction=predictions[idx].tolist()))
                row = dict(shape=shape,case=i,pose=pose.tolist(),paths=paths,tasks=tasks)
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
                print(shape,i,pose,[s["action"] for s in paths[-1]["steps"]],flush=True)


def validate(rows):
    if [(r["shape"],r["case"]) for r in rows]!=[(s,i) for s in SHAPES for i in range(2)]:
        raise ValueError("incomplete objects")
    goals = {}
    for r in rows:
        if [(t["side"],t["mode"],t["goal_id"]) for t in r["tasks"]] != [
                (s,m,j) for s in SIDES for m in MODES for j in range(2)]:
            raise ValueError("incomplete task matrix")
        for t in r["tasks"]:
            key = (r["shape"],t["side"],t["goal_id"])
            if goals.setdefault(key,t["goal"])!=t["goal"] or not 0<=t["index"]<len(BANK):
                raise ValueError("invalid goal or action")


def execute(root, source=None):
    from target import Target
    rows = list(map(json.loads,(root/"plans.jsonl").read_text().splitlines()))
    validate(rows)
    with (root/"tasks.jsonl").open("x") as f:
        for r in rows:
            x = np.load((source or root)/r["shape"]/('private-%d.npy'%r["case"]))
            target = Target(x[0],com_shift=x[1:],shape=r["shape"])
            try:
                for t in r["tasks"]:
                    start,act = stroke(t["side"],BANK[t["index"]])
                    target.reset(start)
                    _,truth,_ = target._record(act)
                    t["actual"] = planar(truth[-1]).tolist()
                print(json.dumps(r,allow_nan=False),file=f)
            finally:
                target.close()


def summary(root):
    rows = list(map(json.loads,(root/"tasks.jsonl").read_text().splitlines()))
    validate(rows)
    for shape in SHAPES:
        for mode in MODES:
            tasks = [t for r in rows if r["shape"]==shape for t in r["tasks"] if t["mode"]==mode]
            e = np.stack([error(t["actual"],t["goal"]) for t in tasks])
            hits = (e<=TOL).all(1).reshape(2,3,2)
            print(shape,mode,hits.sum(),hits.sum((0,2)),e.mean(0).round(2))


if __name__=="__main__":
    stages = {f.__name__:f for f in (capture,plan,execute,summary)}
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=stages)
    p.add_argument("root",type=Path)
    args = p.parse_args()
    stages[args.stage](args.root)
