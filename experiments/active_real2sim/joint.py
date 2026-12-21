"""M0.4 v1: fixed exploratory pushes, independent capture, fit and scoring."""
import argparse
import json
from pathlib import Path
import numpy as np
from belief import PRIOR, Belief
from protocol import DEV, load_episode

TRAIN = [DEV["straight"], (.048,.034,90), (-.041,.018,103)]
TEST = [(.037,.045,76), (-.049,.030,115)]
N = 3


def capture(root):
    from target import Target
    root.mkdir(exist_ok=False)
    (root/"public").mkdir()
    # Synthetic offsets relative to the nominal T, not used as grid points.
    for i, x in enumerate(((.25,.009,-.012), (.37,-.008,.013), (.21,0.,0.))):
        target = Target(x[0], com_shift=x[1:])
        try:
            for j, action in enumerate(TRAIN):
                target.reset()
                target.execute(action).save(root/"public"/f"{i}-{j}.npz")
        finally:
            target.close()
        np.save(root/f"private-{i}.npy", np.asarray(x))


def fit(public, output):
    from replay import Estimate
    from visual import TopFace, register, objective
    engine = Estimate()
    with output.open("x") as f:
        for i in range(N):
            b = Belief()
            for j in range(len(TRAIN)):
                clip = load_episode(public/f"{i}-{j}.npz")
                if not j:
                    render = TopFace(clip)
                fun = objective(clip, engine.at_pose(register(clip)), render)
                row = b.update(fun)
                print(json.dumps(dict(case=i, **row), allow_nan=False), file=f, flush=True)
                print(i, j+1, row["estimate"], row["accepted"], flush=True)


def evaluate(root):
    from target import Target
    from visual import register
    from replay import Estimate
    from check import errors
    fits = list(map(json.loads, (root/"fits.jsonl").read_text().splitlines()))
    assert [(r["case"], r["round"]) for r in fits] == [
        (i,j+1) for i in range(N) for j in range(len(TRAIN))]
    engine = Estimate()
    with (root/"scores.jsonl").open("x") as f:
        for i in range(N):
            true = np.load(root/f"private-{i}.npy")
            target = Target(true[0], com_shift=true[1:])
            try:
                for j, action in enumerate(TEST):
                    target.reset()
                    clip, truth, penetration = target._record(action)
                    engine_j = engine.at_pose(register(clip))
                    def record(method, n, x):
                        _, q = engine_j.replay(clip.motion, x)
                        result = dict(case=i, action=j, method=method, round=n,
                                      mu_error=abs(x[0]-true[0]),
                                      com_mm=1000*np.linalg.norm(x[1:]-true[1:]),
                                      penetration_mm=1000*penetration, **errors(q,truth))
                        print(json.dumps(result, allow_nan=False), file=f)
                    record("prior", 0, PRIOR)
                    record("oracle_physics", 0, true)
                    for r in fits:
                        if r["case"] == i:
                            for key in ("latest", "cumulative", "estimate"):
                                record(key, r["round"], np.array(r[key]))
            finally:
                target.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("capture","fit","evaluate"))
    p.add_argument("root", type=Path)
    args = p.parse_args()
    if args.stage == "capture":
        capture(args.root)
    elif args.stage == "fit":
        fit(args.root/"public", args.root/"fits.jsonl")
    else:
        evaluate(args.root)
