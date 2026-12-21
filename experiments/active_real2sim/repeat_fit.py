"""Repeat the v2 optimization from its recorded poses, no held-out labels."""
from pathlib import Path
import sys
import json
import numpy as np
from visual import objective, TopFace
from replay import Estimate
from protocol import load_episode
from joint import N, TRAIN
from belief import Belief


def main(public, root):
    rows = list(map(json.loads, (root/"fits.jsonl").read_text().splitlines()))
    render = TopFace(load_episode(public/"0-0.npz"))
    engine = Estimate()
    with (root/"repeat.jsonl").open("x") as f:
        for i in range(N):
            for reg in ["raw","refined"]:
                original = [r for r in rows if r["case"] == i and r["registration"] == reg]
                assert len(original) == len(TRAIN)
                sim = engine.at_pose(np.asarray(original[0]["pose"]))
                for rep in (1,2):
                    b = Belief()
                    for j in range(len(TRAIN)):
                        clip = load_episode(public/f"{i}-{j}.npz")
                        row = b.update(objective(clip,sim,render))
                        assert row["cumulative"] == original[j]["coarse"]
                        print(json.dumps(dict(case=i,repeat=rep,registration=reg,**row),
                                         allow_nan=False),file=f,flush=True)
                    print(i,reg,rep,row["estimate"],flush=True)


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
