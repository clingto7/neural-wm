"""Private M4 paired suite builder. Never supply the manifest or service argv to a method."""
import argparse
from dataclasses import astuple
import hashlib
import json
from pathlib import Path
import secrets

import numpy as np

from geometry import Solid, solid
from m24_audit import checked
from m4_tasks import brief


def build(seed, cases, k, budget_s, unseen=0):
    if (cases < 2 or k < 1 or unseen < 0 or budget_s <= 0 or not np.isfinite(budget_s)
            or not 0 <= seed < 2**128):
        raise ValueError("invalid suite settings")
    rng = np.random.default_rng(seed)
    t = Solid(.2,.2,.05,.05,0.,.04)
    objects = []

    def add(group, shape, friction, ballast):
        objects.append(dict(group=group, shape=list(astuple(shape)), friction=friction,
                            ballast=list(ballast), seed=int.from_bytes(rng.bytes(16), "big")))

    add("development", t, .3, (0., -.085))
    add("development", solid("L"), .3, (0., -.065))
    add("physics", t, .58, (-.085, .075))
    objects[-1]["seed"] = objects[0]["seed"]  # Match camera noise, starts and goals to T.
    add("geometry", Solid(.18,.17,.052,.04,.034,.04), .3, (0., -.065))
    # Generate only on a private evaluator after the method is locked.
    for _ in range(unseen):
        width, length = rng.uniform(.14,.19,2)
        stem, bar = rng.uniform(.035,.06,2)
        offset = rng.uniform(0., (width-stem)/2)
        shape = Solid(width,length,stem,bar,offset,.04)
        add("unseen", shape, rng.uniform(.18,.65), (0., -.5*length+.017))
    return dict(version="m4-suite-1", seed=seed, cases=cases, k=k, budget_s=budget_s,
                unseen=unseen, profile="B", tasks={t:brief(t) for t in ("pose","region")},
                objects=objects)


def select(path, digest, index, task):
    suite = json.loads(checked(path, digest))
    keys = ("seed","cases","k","budget_s","unseen")
    if suite != build(*(suite[k] for k in keys)):
        raise ValueError("inconsistent suite version, thresholds or assets")
    if task not in suite["tasks"] or not 0 <= index < len(suite["objects"]):
        raise ValueError("invalid suite entry")
    return suite, suite["objects"][index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cases", type=int, default=2)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--budget-s", type=float, default=16.)
    parser.add_argument("--unseen", type=int, default=0)
    args = parser.parse_args()
    suite = build(secrets.randbits(128), args.cases, args.k, args.budget_s, args.unseen)
    data = json.dumps(suite, sort_keys=True, allow_nan=False).encode()
    with args.out.open("xb") as f:
        f.write(data)
    print(hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
