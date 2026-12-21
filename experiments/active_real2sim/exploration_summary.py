"""Average random paths within case, then average equal-weight cases."""
from itertools import combinations, permutations
import json
from pathlib import Path
import sys
import numpy as np
from exploration import N, OPTIONS, HELD, V2

MODES = ("fixed","uniform","prior","active")


def concordance(spread, gain):
    """Count concordant, discordant and tied pairs per metric."""
    products = np.array([(spread[a]-spread[b])*(gain[a]-gain[b])
                         for a,b in combinations(spread,2)])
    return np.stack([(products>0).sum(0),(products<0).sum(0),(products==0).sum(0)])


def diagnose(paths, orders, curves):
    # Compare continuations only at the same prefix as the active policy.
    errors = {}
    for pair, curve in zip(orders["uniform"], curves["uniform"]):
        for t in range(3):
            prefix = pair[:t]
            if prefix in errors:
                np.testing.assert_array_equal(errors[prefix], curve[t])
            errors[prefix] = curve[t]
    active = next(p for p in paths if p["mode"]=="active")
    order, = orders["active"]
    stats = []
    for t in (1,2):
        prefix = order[:t-1]
        spread = {int(k):v for k,v in active["steps"][t]["spread"].items()}
        if set(spread)!=set(OPTIONS)-set(prefix) or max(spread,key=spread.get)!=order[t-1]:
            raise ValueError("invalid active choice")
        gain = {a:errors[prefix]-errors[prefix+(a,)] for a in spread}
        chosen = gain[order[t-1]]
        np.testing.assert_array_equal(errors[order[:t]],curves["active"][0][t])
        stats.append(np.vstack((concordance(spread,gain),
                                chosen-np.mean(list(gain.values()),axis=0),
                                np.max(list(gain.values()),axis=0)-chosen)))
    return np.stack(stats)


def summarize(root, count=N):
    fits = list(map(json.loads,(root/"fits.jsonl").read_text().splitlines()))
    if [r["case"] for r in fits] != list(range(count)):
        raise ValueError("incomplete fits")
    scores = {}
    for r in map(json.loads,(root/"scores.jsonl").read_text().splitlines()):
        key = (r["case"],r["winner"],r["test"])
        metric = np.array([r["mm"],r["deg"]])
        if key in scores or not np.isfinite(metric).all():
            raise ValueError("invalid score")
        scores[key] = metric
    cases, symmetric, diagnostics = [], [], []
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
        symmetric.append(by_mode["uniform"][orders["uniform"].index((1,2))])
        diagnostics.append(diagnose(row["paths"],orders,by_mode))
        case = np.stack([np.mean(by_mode[m],axis=0) for m in MODES])
        np.testing.assert_allclose(case[:,0],np.tile(case[0,0],(len(MODES),1)))
        cases.append(case)
        print(i, "prior",orders["prior"],"active",orders["active"],
              "active minus uniform", (case[-1,2]-case[1,2]).round(3))
    for pair, values in pairs.items():
        if pair[0] < pair[1]:
            np.testing.assert_allclose(values,pairs[pair[::-1]])
            print("post hoc",pair,np.mean(values,axis=0).round(3))
    final = np.stack([pairs[p] for p in combinations(OPTIONS,2)])
    print("012", np.mean(symmetric,axis=0).round(3))
    active = np.stack(cases)[:,MODES.index("active"),-1]
    delta = active-final[0]
    print("active minus 012 per case",delta.round(3))
    print("active beats 012", (delta<0).sum(axis=0))
    print("active beats 012 on mirror means",(delta.reshape(-1,2,2).mean(1)<0).sum(0))
    print("any pair strictly improves both over 012",
          (final<final[0]).all(axis=2).any(axis=0).sum())
    print("best fixed per metric",final.mean(axis=1).min(axis=0).round(3))
    print("best per case per metric",final.min(axis=0).mean(axis=0).round(3))
    for t, data in enumerate(np.stack(diagnostics).transpose(1,0,2,3),2):
        print("push",t,"agree/disagree/tie",data[:,:3].sum(0).astype(int),
              "gain vs uniform",data[:,3].mean(0).round(3),
              "regret",data[:,4].mean(0).round(3))
        print("case counts",data[:,:3].astype(int).tolist())
    return np.stack(cases)


if __name__ == "__main__":
    results = summarize(Path(sys.argv[1]),len(V2) if sys.argv[2:]==["v2"] else N)
    for name, curve in zip(MODES,results.mean(axis=0)):
        print(name, curve.round(3).tolist())
