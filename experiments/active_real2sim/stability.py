"""M0.4 v2 paired ablation. Fit only sees the nine public v1 episodes."""
import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np
from belief import Belief, GRID, PRIOR
from joint import N, TRAIN, TEST
from protocol import load_episode

DENSE = np.array(list(product((.16,.23,.30,.37,.44),
                              (-.01,-.005,0.,.005,.01),
                              (-.015,-.0075,0.,.0075,.015))))
COARSE = np.array([np.flatnonzero((DENSE == a).all(axis=1)).item() for a in GRID])


def accumulate(old, fresh):
    if old.shape != fresh.shape or not np.isfinite(fresh).all() or np.any(fresh < 0):
        raise ValueError("invalid RGB evidence")
    total = old + fresh
    return total, DENSE[total.argmin()], GRID[total[COARSE].argmin()]


def fit(public, output):
    from replay import Estimate
    from visual import objective, TopFace, register
    from refine import refine
    sim = Estimate()
    render = TopFace(load_episode(public/"0-0.npz"))
    with output.open("x") as f:
        for i in range(N):
            # All three resets use identical RGB initial frames. Reuse the
            # first-frame registration, never any subsequent object state.
            clip0 = load_episode(public/f"{i}-0.npz")
            raw = register(clip0)
            refined = refine(clip0, raw, render)
            for label, pose in [("raw", raw), ("refined", refined)]:
                engine = sim.at_pose(pose)
                scores = np.zeros(len(DENSE))
                b = Belief()
                for j in range(len(TRAIN)):
                    clip = load_episode(public/f"{i}-{j}.npz")
                    np.testing.assert_array_equal(clip.rgb[0], clip0.rgb[0])
                    fun = objective(clip, engine, render)
                    fresh = np.array([fun(x) for x in DENSE])
                    scores, dense, coarse = accumulate(scores, fresh)
                    update = b.update(fun)
                    np.testing.assert_allclose(scores[COARSE], update["grid_loss"], atol=1e-5)
                    row = dict(case=i, round=j+1, registration=label, pose=pose.tolist(),
                               dense=dense.tolist(), coarse=coarse.tolist(),
                               gradient=update["estimate"], scores=scores.tolist())
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                print(i, label, row["dense"], row["gradient"], flush=True)


def evaluate(source, out):
    from visual import TopFace, register
    from replay import Estimate
    from target import Target
    from check import errors
    from refine import refine
    rows = list(map(json.loads, (out/"fits.jsonl").read_text().splitlines()))
    assert len(rows) == 2*N*len(TRAIN)
    sim = Estimate()
    render = TopFace(load_episode(source/"public/0-0.npz"))
    with (out/"scores.jsonl").open("x") as f:
        for i in range(N):
            x = np.load(source/f"private-{i}.npy")
            target = Target(x[0], com_shift=x[1:])
            try:
                for j, action in enumerate(TEST):
                    target.reset()
                    clip, truth, _ = target._record(action)
                    pose = register(clip)
                    poses = {"raw":pose, "refined":refine(clip,pose,render)}
                    for name, p in poses.items():
                        engine = sim.at_pose(p)
                        def score(method, n, reg, theta):
                            theta = np.array(theta)
                            _, q = engine.replay(clip.motion, theta)
                            record = dict(case=i, action=j, method=method, round=n,
                                          fit=reg, test=name, mu_error=abs(theta[0]-x[0]),
                                          com_mm=1000*np.linalg.norm(theta[1:]-x[1:]),
                                          **errors(q,truth))
                            print(json.dumps(record,allow_nan=False),file=f)
                        score("prior",0,"none",PRIOR)
                        score("oracle",0,"none",x)
                        for row in rows:
                            if row["case"] == i:
                                for method in ("coarse","dense","gradient"):
                                    score(method,row["round"],row["registration"],row[method])
            finally:
                target.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("fit","evaluate"))
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    if args.stage == "fit":
        args.out.mkdir(exist_ok=False)
        fit(args.source/"public",args.out/"fits.jsonl")
    else:
        evaluate(args.source,args.out)
