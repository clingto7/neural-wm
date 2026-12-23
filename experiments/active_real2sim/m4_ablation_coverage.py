"""Estimate action-set coverage after freezing all paired experts. Never train on these rows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from m4_ablation import digest, metrics, read, save
from m4_teacher import Expert, execute, init_worker


def coverage(groups):
    return dict(cases=len(groups),reachable=sum(
        any(metrics([row])["within_30mm_15deg"] for row in group) for group in groups),
        failed=sum(not r["ok"] for group in groups for r in group),
        hindsight=metrics([max(group,key=lambda row:row["reward"]) for group in groups]))


def run(path, base):
    report = read(base/"comparison.json")["initial"]
    if report["world"] != digest(path/"manifest.json"):
        raise ValueError("different world")
    actions = Expert(base/"ab-initial"/"single.npz").actions.tolist()
    held = read(base/"ab-initial"/"single-evaluation.json")
    t = perf_counter()
    with ProcessPoolExecutor(2,initializer=init_worker,initargs=(path,)) as pool:
        groups = []
        for record in held:
            case = {k:record[k] for k in ("start","goal","values")}
            groups.append(list(pool.map(execute,[dict(case,action=a) for a in actions])))
    result = dict(coverage(groups),groups=groups,wall_s=perf_counter()-t)
    save(base/"coverage.json",result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("base",type=Path)
    run(**vars(p.parse_args()))
