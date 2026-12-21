"""Offline diagnostic only: choose one of two recorded pushes after one prefix."""
import argparse
import json
from pathlib import Path
import numpy as np
from joint import N, TRAIN, TEST
from protocol import FRAMES, START, commands, load_episode
from stability import DENSE


def disagreement(poses, shape="T"):
    """RMS spread (mm) of T corners around their ensemble mean, all frames."""
    # Quaternion rotations keep the score independent of quaternion sign.
    from geometry import MeshAsset, surface
    if isinstance(shape,MeshAsset):
        # Four support samples, independent of vertex ordering.
        xy = shape.vertices[:,:2]
        directions = np.array([[-1,1],[1,1],[-1,-1],[1,-1]])
        points = shape.vertices[(xy @ directions.T).argmax(0)]
    else:
        points = surface(shape)[0][[6,5,0,1]]
    points[:,2] = 0.
    v = poses[...,None,4:]
    r = 2*np.cross(v, points)
    world = poses[...,None,:3]+points+poses[...,None,3:4]*r+np.cross(v,r)
    return 1000*float(np.sqrt(world.var(axis=0).sum(axis=-1).mean()))


def choose(engine, hypotheses):
    scores = []
    for action in TRAIN[1:]:
        u = commands(START, action)
        q = np.stack([engine.forecast(u,x)[FRAMES] for x in hypotheses])
        if not np.isfinite(q).all():
            raise FloatingPointError("invalid forecast")
        scores.append(disagreement(q))
    return dict(index=1+int(np.argmax(scores)), spread=scores)


def plan(public, out):
    from visual import objective, TopFace, register
    from refine import refine
    from replay import Estimate
    out.mkdir(exist_ok=False)
    sim = Estimate()
    with (out/"choices.jsonl").open("x") as f:
        for i in range(N):
            clip = load_episode(public/f"{i}-0.npz")
            render = TopFace(clip)
            pose = refine(clip,register(clip),render)
            engine = sim.at_pose(pose)
            fun = objective(clip,engine,render)
            losses = np.array([fun(x) for x in DENSE])
            top = np.argsort(losses,kind="stable")[:8]
            row = dict(case=i, pose=pose.tolist(), first=losses.tolist(),
                       active=choose(engine,DENSE[top]), prior=choose(engine,DENSE))
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(i, row["active"], row["prior"],flush=True)


def fit(public, out):
    from visual import objective, TopFace
    from replay import Estimate
    sim = Estimate()
    choices = list(map(json.loads,(out/"choices.jsonl").read_text().splitlines()))
    assert [r["case"] for r in choices] == list(range(N))
    with (out/"fits.jsonl").open("x") as f:
        for r in choices:
            i = r["case"]
            engine = sim.at_pose(np.asarray(r["pose"]))
            # Independent alternatives. Neither update sees the other push.
            first = np.array(r["first"])
            fits = [DENSE[first.argmin()].tolist()]
            for j in (1,2):
                clip = load_episode(public/f"{i}-{j}.npz")
                fun = objective(clip,engine,TopFace(clip))
                scores = first + np.array([fun(x) for x in DENSE])
                fits.append(DENSE[scores.argmin()].tolist())
            print(json.dumps(dict(case=i, fits=fits, active=r["active"]["index"],
                                  prior=r["prior"]["index"]),allow_nan=False),file=f)


def evaluate(source, out):
    from replay import Estimate
    from visual import TopFace, register
    from refine import refine
    from check import errors
    from target import Target
    rows = list(map(json.loads,(out/"fits.jsonl").read_text().splitlines()))
    assert [r["case"] for r in rows] == list(range(N))
    sim = Estimate()
    with (out/"scores.jsonl").open("x") as f:
        for row in rows:
            i = row["case"]
            x = np.load(source/f"private-{i}.npy")
            target = Target(x[0], com_shift=x[1:])
            try:
                for j, action in enumerate(TEST):
                    target.reset()
                    clip, truth, _ = target._record(action)
                    engine = sim.at_pose(refine(clip,register(clip),TopFace(clip)))
                    for option, theta in enumerate(row["fits"]):
                        _, q = engine.replay(clip.motion,theta)
                        result = dict(case=i,test=j,option=option,active=row["active"],
                                      prior=row["prior"],com_mm=1000*np.linalg.norm(theta[1:]-x[1:]),
                                      mu_error=abs(theta[0]-x[0]),**errors(q,truth))
                        print(json.dumps(result,allow_nan=False),file=f)
            finally:
                target.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("plan","fit","evaluate"))
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    if args.stage == "plan":
        plan(args.source/"public",args.out)
    elif args.stage == "fit":
        fit(args.source/"public",args.out)
    else:
        evaluate(args.source,args.out)
