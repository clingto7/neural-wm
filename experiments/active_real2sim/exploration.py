"""M0.5 v1. Branch on reset episodes, freeze all decisions before scoring."""
import argparse
from itertools import permutations
import json
from pathlib import Path
import numpy as np
from protocol import DEV, START, FRAMES, commands, load_episode
from second_push import disagreement
from stability import DENSE, accumulate

N = 6
OPTIONS = (1, 2, 3, 4)
ACTIONS = (DEV["straight"],) + tuple(
    (x, START[1]+float(np.sqrt(.19**2-x*x)), 96)
    for x in (.035, -.035, .068, -.068))
HELD = ((.024,.033,82), (-.024,.033,82), (.056,.039,110), (-.056,.039,110))


def capture(root):
    from target import Target
    root.mkdir(exist_ok=False)
    public = root/"public"
    public.mkdir()
    for i, x in enumerate(((.19,.007,.011),(.19,-.007,.011),
                           (.28,.003,-.012),(.28,-.003,-.012),
                           (.41,.009,-.004),(.41,-.009,-.004))):
        target = Target(x[0], com_shift=x[1:])
        try:
            np.save(root/f"private-{i}.npy", x)
            for j, action in enumerate(ACTIONS):
                target.reset()
                target.execute(action).save(public/f"{i}-{j}.npz")
        finally:
            target.close()


def branch(evidence, forecasts, mode, order=()):
    loss = np.zeros(len(DENSE))
    used = []
    steps = []
    for t in range(3):
        spread = {}
        if t == 0:
            action = 0
        elif mode in ("active", "prior"):
            indices = (np.argsort(loss, kind="stable")[:8] if mode == "active"
                       else np.arange(len(DENSE)))
            for j in OPTIONS:
                if j not in used:
                    spread[j] = disagreement(forecasts(j)[indices])
            if not np.isfinite(list(spread.values())).all():
                raise FloatingPointError("invalid spread")
            action = max(spread, key=spread.get)
        else:
            action = order[t-1]
        if action in used or action not in range(len(ACTIONS)):
            raise ValueError("invalid push")
        used.append(action)
        loss, _, _ = accumulate(loss, evidence(action))
        steps.append(dict(action=action, spread=spread, winner=int(loss.argmin())))
    return dict(mode=mode, steps=steps)


def fit(public, root):
    from functools import lru_cache
    from replay import Estimate
    from visual import objective, register, TopFace
    from refine import refine
    sim = Estimate()
    with (root/"fits.jsonl").open("x") as f:
        for i in range(N):
            first = load_episode(public/f"{i}-0.npz")
            render = TopFace(first)
            pose = refine(first, register(first), render)
            engine = sim.at_pose(pose)

            @lru_cache(None)
            def forecasts(j):
                cmd = commands(START, ACTIONS[j])
                return np.stack([engine.forecast(cmd,x)[FRAMES] for x in DENSE])

            @lru_cache(None)
            def evidence(j):
                clip = load_episode(public/f"{i}-{j}.npz")
                if not np.array_equal(first.rgb[0], clip.rgb[0]):
                    raise ValueError("expected identical reset")
                np.testing.assert_allclose(clip.motion.command, commands(START,ACTIONS[j]))
                fun = objective(clip, engine, render)
                return np.array([fun(x) for x in DENSE])

            paths = [branch(evidence, forecasts, m) for m in ("active","prior")]
            paths.append(branch(evidence, forecasts, "fixed", (1,4)))
            paths.extend(branch(evidence, forecasts, "uniform", p)
                         for p in permutations(OPTIONS,2))
            row = dict(case=i, pose=pose.tolist(), paths=paths)
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(i, [s["action"] for s in paths[0]["steps"]],flush=True)


def evaluate(root):
    from replay import Estimate
    from target import Target
    from visual import register, TopFace
    from refine import refine
    from check import errors
    fits = list(map(json.loads,(root/"fits.jsonl").read_text().splitlines()))
    if [r["case"] for r in fits] != list(range(N)):
        raise ValueError("incomplete fits")
    sim = Estimate()
    with (root/"scores.jsonl").open("x") as f:
        for row in fits:
            i = row["case"]
            x = np.load(root/f"private-{i}.npy")
            target = Target(x[0], com_shift=x[1:])
            winners = sorted({s["winner"] for p in row["paths"] for s in p["steps"]})
            try:
                for j, action in enumerate(HELD):
                    target.reset()
                    clip, truth, _ = target._record(action)
                    engine = sim.at_pose(refine(clip,register(clip),TopFace(clip)))
                    for w in winners:
                        _, q = engine.replay(clip.motion,DENSE[w])
                        result = dict(case=i,test=j,winner=w,**errors(q,truth))
                        print(json.dumps(result,allow_nan=False),file=f,flush=True)
            finally:
                target.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("capture","fit","evaluate"))
    p.add_argument("root",type=Path)
    args = p.parse_args()
    if args.stage == "capture":
        capture(args.root)
    elif args.stage == "fit":
        fit(args.root/"public",args.root)
    else:
        evaluate(args.root)
