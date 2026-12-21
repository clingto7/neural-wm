"""M1.3 smoke test. One reset per two-stroke task, RGB feedback at tick 240."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from multi_push import SHAPES, validate
from protocol import START, STEPS, commands
from push_task import TOL, error, planar
from stability import DENSE

FIRST = (0.,-.02,82)
FOLLOW = tuple((x/1000,y/1000,t) for x in (0,20,-20,40,-40)
               for y in (70,100,130) for t in (72,100))


def choose(sim, clip, shape, theta, goal):
    from visual import register, TopFace
    from refine import refine
    if clip.motion.tick[-1]!=STEPS:
        raise ValueError("expected first stroke")
    last = replace(clip,rgb=clip.rgb[-1:])
    pose = refine(last,register(last,shape),TopFace(last,shape))
    start = clip.motion.xy[-1]
    engine = sim.at_pose(pose,tool=start)
    predictions = [planar(engine.forecast(commands(start,a),theta)[-1]) for a in FOLLOW]
    costs = [np.sum((error(p,goal)/TOL)**2) for p in predictions]
    if not np.isfinite(costs).all():
        raise ValueError("nonfinite prediction")
    idx = int(np.argmin(costs))
    return dict(observed=planar(pose).tolist(),action=FOLLOW[idx],
                prediction=predictions[idx].tolist())


def run(source,out,*,mesh_root=None):
    from replay import Estimate
    from target import Target
    from geometry import MeshAsset
    plans = source if mesh_root is None else mesh_root
    rows = list(map(json.loads,(plans/"plans.jsonl").read_text().splitlines()))
    validate(rows)
    out.mkdir(exist_ok=False)
    with (out/"runs.jsonl").open("x") as f:
        for idx,shape in enumerate(SHAPES):
            # Reference model is confined to generating common benchmark goals.
            reference = Estimate(shape=shape)
            obj = shape if mesh_root is None else MeshAsset.load(mesh_root/str(idx))
            sim = reference if mesh_root is None else Estimate(shape=obj)
            ref = np.array([.33,0.,0.])
            for r in rows:
                if r["shape"]!=shape:
                    continue
                i = r["case"]
                path, = [p for p in r["paths"] if p["mode"]=="active"]
                theta = DENSE[path["steps"][-1]["winner"]]
                x = np.load(source/shape/f"private-{i}.npy")
                target = Target(x[0],com_shift=x[1:],shape=shape)
                try:
                    for side in (-1,1):
                        # Reference goal from an independent uncalibrated two-stroke scene.
                        u = np.vstack((commands(START,FIRST),
                                       commands(FIRST[:2],(.028*side,.105,88))))
                        goal = planar(reference.forecast(u,ref)[-1])
                        target.reset()
                        clip,q1,_ = target._record(FIRST)
                        decision = choose(sim,clip,obj,theta,goal)
                        next_clip,q2,_ = target._record(decision["action"])
                        np.testing.assert_array_equal(q1[-1],q2[0])
                        np.testing.assert_array_equal(clip.motion.xy[-1],next_clip.motion.xy[0])
                        if next_clip.motion.tick[0]!=STEPS or next_clip.motion.tick[-1]!=2*STEPS:
                            raise ValueError("timeline interrupted")
                        row = dict(shape=shape,case=i,side=side,goal=goal.tolist(),
                                   first=planar(q1[-1]).tolist(),actual=planar(q2[-1]).tolist(),
                                   last_frame_motion=error(planar(q1[-1]),planar(q1[-9])).tolist(),
                                   **decision)
                        print(json.dumps(row,allow_nan=False),file=f,flush=True)
                finally:
                    target.close()


def summary(out):
    rows = list(map(json.loads,(out/"runs.jsonl").read_text().splitlines()))
    if [(r["shape"],r["case"],r["side"]) for r in rows]!=[
            (s,i,d) for s in SHAPES for i in range(2) for d in (-1,1)]:
        raise ValueError("incomplete rollouts")
    for s in SHAPES:
        batch = [r for r in rows if r["shape"]==s]
        reg = np.stack([error(r["observed"],r["first"]) for r in batch])
        final = np.stack([error(r["actual"],r["goal"]) for r in batch])
        print(s,"registration",reg.mean(0).round(2),"task",final.mean(0).round(2),
              "success",int((final<=TOL).all(1).sum()))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    run(args.source,args.out)
    summary(args.out)
