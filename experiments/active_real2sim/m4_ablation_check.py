"""Audit pairing before summarizing the small development ablation."""
import argparse
from pathlib import Path
from statistics import mean

from m4_ablation import LABELS, MODES, digest, frozen, metrics, read, save


def paired(rows, fields, count, previous):
    current = [[r[f] for f in fields] for r in rows]
    if len(current) != count or (previous is not None and current != previous):
        raise ValueError(f"unpaired {fields}")
    return current


def prediction(evaluation, label):
    rows = evaluation["initial" if label == "initial" else "joint"]
    if len(rows) != 3:
        raise ValueError("expected three hypotheses")
    return {engine:mean(r[engine]["objective"] for r in rows) for engine in ("mjx","native")}


def compare(base, fixed, active):
    report = {}
    train = test = settings = None
    reference = frozen(active,"active")
    baseline = read(active/"evaluation.json")
    for label in LABELS:
        source = fixed if label == "fixed" else active
        obs = frozen(source,label)["inputs"]
        ev = read(source/"evaluation.json")
        if (ev["held"] != baseline["held"] or ev["initial"] != baseline["initial"]
                or obs[0] != reference["inputs"][0]
                or obs[1]["times_s"] != reference["inputs"][1]["times_s"]):
            raise ValueError("probe or prediction mismatch")
        if ev["held"]["sha256"] in [r["sha256"] for r in obs]:
            raise ValueError("held-out probe reused")
        run = base/("ab-"+label)
        summary = read(run/"summary.json")
        if summary["label"] != label or summary["source"] != digest(source/"frozen.json"):
            raise ValueError("wrong source")
        settings = paired([summary],("world","seed","actions","count"),1,settings)
        for mode in MODES:
            records = read(run/(mode+".json"))
            held = read(run/(mode+"-evaluation.json"))
            train = paired(records,("key","start","goal","action"),2*summary["actions"],train)
            test = paired(held,("start","goal","values"),summary["count"],test)
            row = summary["results"][mode]
            if (row["sha256"] != digest(run/(mode+".npz"))
                    or row["failed_training"] != sum(not r["ok"] for r in records)
                    or any(row[k] != v for k,v in metrics(held).items())):
                raise ValueError("model or metrics mismatch")
        summary.update(prediction=prediction(ev,label), held=ev["held"]["sha256"],
                       interaction_s=obs[-1]["times_s"][-1],
                       shared_exploration_with="active" if label == "initial" else None,
                       exploration_wall_s=ev["exploration_wall_s"])
        report[label] = summary
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base","fixed","active","out"):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    save(args.out,compare(args.base,args.fixed,args.active))
