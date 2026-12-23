"""Post-freeze diagnostic. Compare action libraries on the same fresh cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from m4_ablation import digest, metrics, read, save, tests
from m4_ablation_coverage import coverage
from m4_rich import grid, init_proxy, simulate
from m4_teacher import execute, init_worker
from m4_world import World


def witness(rows):
    # Prefer joint feasibility, then reward. This uses synthetic properties and goals.
    return max(rows,key=lambda row:(metrics([row])["within_30mm_15deg"],row["reward"]))


def run(path,base):
    report = read(base/"comparison.json")["initial"]
    if report["world"] != digest(path/"manifest.json"):
        raise ValueError("different world")
    held = tests(path,report["seed"]+1,report["count"])
    saved = World(path).saved
    actions = dict(original=np.random.default_rng(1901).uniform(
        [-.5,-.75,-.9],[.5,.75,.9],size=(16,3)),rich=grid())
    out = {}
    t = perf_counter()
    with ProcessPoolExecutor(2,initializer=init_proxy,initargs=(saved,)) as pool:
        for label,choices in actions.items():
            n = len(choices)
            inputs = [dict(case,action=a.tolist()) for case in held for a in choices]
            rows = list(pool.map(simulate,inputs,chunksize=8))
            groups = [rows[i:i+n] for i in range(0,len(rows),n)]
            selected = [dict(case,action=witness(group)["action"])
                        for case,group in zip(held,groups,strict=True)]
            out[label] = dict(proxy=coverage(groups),selected=selected)
            save(base/(label+"-proxy.json"),groups)
    with ProcessPoolExecutor(2,initializer=init_worker,initargs=(path,)) as pool:
        for result in out.values():
            rows = list(pool.map(execute,result["selected"]))
            result.update(full=metrics(rows),records=rows)
    save(base/"screening.json",dict(wall_s=perf_counter()-t,results=out))


def nominal(path,base):
    # Hold expert, observed state, goal and action fixed. Replace only the physics.
    source = base/"ab-initial"
    held = read(source/"single-evaluation.json")
    values = read(source/"single.json")[0]["values"]
    inputs = [dict(start=r["start"],goal=r["goal"],action=r["action"],values=values) for r in held]
    with ProcessPoolExecutor(2,initializer=init_worker,initargs=(path,)) as pool:
        rows = list(pool.map(execute,inputs))
    save(base/"nominal.json",dict(nominal=metrics(rows),varied=metrics(held),records=rows))


def extended(path,base):
    # Post-hoc diagnostic only. Preserve both tested libraries, add independent samples.
    t = perf_counter()
    left = read(base/"original-proxy.json")
    right = read(base/"rich-proxy.json")
    choices = np.random.default_rng(2021).uniform([-.8,-.85,-.8],[.8,.85,1.],size=(140,3))
    held = [{k:rows[0][k] for k in ("start","goal","values")} for rows in left]
    inputs = [dict(case,action=a.tolist()) for case in held for a in choices]
    with ProcessPoolExecutor(2,initializer=init_proxy,initargs=(World(path).saved,)) as pool:
        rows = list(pool.map(simulate,inputs,chunksize=8))
    groups = [a+b+rows[140*i:140*(i+1)] for i,(a,b) in enumerate(zip(left,right,strict=True))]
    selected = [dict(case,action=witness(group)["action"])
                for case,group in zip(held,groups,strict=True)]
    with ProcessPoolExecutor(2,initializer=init_worker,initargs=(path,)) as pool:
        verified = list(pool.map(execute,selected))
    save(base/"extended.json",dict(proxy=coverage(groups),full=metrics(verified),
                                   records=verified,wall_s=perf_counter()-t))
    save(base/"added-proxy.json",rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("base",type=Path)
    args = p.parse_args()
    run(**vars(args))
    nominal(**vars(args))
    extended(**vars(args))
