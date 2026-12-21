"""Average random paths within case, then average equal-weight cases."""
from itertools import permutations
import json
from pathlib import Path
import sys
import numpy as np
from exploration import N, OPTIONS, HELD

MODES = ("fixed","uniform","prior","active")


def summarize(root):
    fits = list(map(json.loads,(root/"fits.jsonl").read_text().splitlines()))
    if [r["case"] for r in fits] != list(range(N)):
        raise ValueError("incomplete fits")
    scores = {}
    for r in map(json.loads,(root/"scores.jsonl").read_text().splitlines()):
        key = (r["case"],r["winner"],r["test"])
        metric = np.array([r["mm"],r["deg"]])
        if key in scores or not np.isfinite(metric).all():
            raise ValueError("invalid score")
        scores[key] = metric
    cases = []
    pairs = {p: [] for p in permutations(OPTIONS,2)}
    for row in fits:
        i = row["case"]
        by_mode = {m:[] for m in MODES}
        orders = {m:[] for m in MODES}
        for path in row["paths"]:
            steps = path["steps"]
            order = tuple(s["action"] for s in steps)
            if len(order)!=3 or order[0]!=0 or len(set(order)&set(OPTIONS))!=2:
                raise ValueError("invalid path")
            orders[path["mode"]].append(order[1:])
            by_mode[path["mode"]].append([
                np.mean([scores[i,s["winner"],j] for j in range(len(HELD))],axis=0)
                for s in steps])
        if (sorted(orders["uniform"]) != list(permutations(OPTIONS,2))
                or orders["fixed"] != [(1,4)]
                or len(orders["prior"])!=1 or len(orders["active"])!=1):
            raise ValueError("incomplete branches")
        for pair, curve in zip(orders["uniform"], by_mode["uniform"]):
            pairs[pair].append(curve[-1])
        case = np.stack([np.mean(by_mode[m],axis=0) for m in MODES])
        np.testing.assert_allclose(case[:,0],np.tile(case[0,0],(len(MODES),1)))
        cases.append(case)
        print(i, "prior",orders["prior"],"active",orders["active"],
              "active minus uniform", (case[-1,2]-case[1,2]).round(3))
    for pair, values in pairs.items():
        if pair[0] < pair[1]:
            np.testing.assert_allclose(values,pairs[pair[::-1]])
            print("post hoc",pair,np.mean(values,axis=0).round(3))
    return np.stack(cases)


if __name__ == "__main__":
    results = summarize(Path(sys.argv[1]))
    for name, curve in zip(MODES,results.mean(axis=0)):
        print(name, curve.round(3).tolist())
