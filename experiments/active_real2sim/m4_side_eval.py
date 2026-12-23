"""Private post-run development comparison with the original two-stroke MPC."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from m4_eval import evaluate
from m4_package import digest


def read(root):
    tag = digest(root/"package.zip")
    if tag != (root/"digest").read_text().strip():
        raise ValueError("unrecognized package")
    with ZipFile(root/"package.zip") as archive:
        estimates = [archive.read(name) for name in ("estimate.mjb","world","controller.json")]
    audit = root/"audit"
    with audit.open() as f:
        rows = [json.loads(line) for line in f if line.startswith('{"lifecycle"')]
    outcome = evaluate(rows)
    events = [row["lifecycle"] for row in rows]
    if not outcome["session_end"] or outcome["missing_first"] or len(outcome["cases"])!=3:
        raise ValueError("expected three completed deployments")
    initial = [(e["xy_m"],e["goal"]) for e in events if e["event"]=="reset"]
    scores, times, reasons = [], [], []
    for attempts in outcome["cases"]:
        attempt, = attempts
        if attempt["binding"]["policy"] != tag:
            raise ValueError("changed policy")
        scores.append(attempt["score"])
        times.append(attempt["time_s"])
        reasons.append(attempt["reason"])
    metrics = dict(scores=scores,times=times,reasons=reasons,success=outcome["first_success_rate"],
                   mean=float(np.mean(scores)),policy=tag,audit=digest(audit))
    return (estimates,initial,events[0]["task"]),metrics


def compare(original, candidate):
    old,a = read(original)
    new,b = read(candidate)
    if old!=new:
        raise ValueError("different model, task, initial state or goal")
    return dict(task=old[-1],original=a,candidate=b)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original",type=Path)
    p.add_argument("candidate",type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.original,args.candidate),indent=2,allow_nan=False))
