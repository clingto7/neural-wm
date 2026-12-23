"""Private post-run comparison of PIN transfer and M4 MPC on identical development cases."""
import argparse
import json
from pathlib import Path

import numpy as np

from m4_eval import evaluate
from m4_package import digest


def trial(path, archive, tag):
    if digest(archive) != tag:
        raise ValueError("archive mismatch")
    with path.open() as stream:
        events = [json.loads(line)["lifecycle"] for line in stream if line.startswith('{"lifecycle"')]
    session = events[0]
    config = {k: session[k] for k in ("seed", "fixture", "task", "cases", "k", "profile", "budget_s")}
    result = evaluate([dict(lifecycle=e) for e in events])
    if not result["session_end"] or result["missing_first"]:
        raise ValueError("incomplete deployment")
    starts = [(e["xy_m"], e["goal"]) for e in events if e["event"] == "reset"]
    contacts = [e["tool_object_contact_s"] for e in events if e["event"] == "end_attempt"]
    cases = []
    for attempts, contact in zip(result["cases"], contacts, strict=True):
        row, = attempts
        if row["binding"]["policy"] != tag or row["trial"] != 1:
            raise ValueError("invalid first attempt")
        cases.append(dict(overlap=row["score"], error=1-row["score"], success=row["success"],
                          reason=row["reason"], seconds=row["time_s"], contact_s=contact))
    return (config, starts), dict(cases=cases, first_success_rate=result["first_success_rate"],
                                  retries=0, mean_error=np.mean([c["error"] for c in cases]),
                                  archive=tag, audit=digest(path))


def compare(run, task, mpc):
    base = run/task
    data = json.loads((base/"evaluation.json").read_text())
    key, ppo = trial(base/"audit", run/"actor.zip", data["policy"])
    if ppo["audit"] != data["audit"] or key[0]["task"] != task:
        raise ValueError("changed audit")
    reference = mpc/"p2"
    other, baseline = trial(reference/"audit", reference/"package.zip",
                            (reference/"digest").read_text().strip())
    if key != other:
        raise ValueError("unmatched cases or conditions")
    return dict(config=key[0], ppo=ppo, mpc=baseline)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("task", choices=["pose", "region"])
    p.add_argument("mpc", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.run, args.task, args.mpc), indent=2, allow_nan=False))
