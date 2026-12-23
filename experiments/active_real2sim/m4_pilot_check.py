"""Maintainer-side checks of isolated operator records against private station logs."""
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from m4_eval import evaluate
from m4_package import digest
from vip_host import encode


def check(root, audit_sha, trace_sha):
    if digest(root/"audit") != audit_sha or digest(root/"trace") != trace_sha:
        raise ValueError("archive mismatch")
    prev = "0"*64
    events = []
    with (root/"trace").open() as stream:
        for record in map(json.loads,stream):
            tag = record.pop("digest")
            if prev != record["prev"] or hashlib.sha256(encode(record).encode()).hexdigest() != tag:
                raise ValueError("journal mismatch")
            prev = tag
            events.append(record)
    labels = [r["event"] for r in events]
    def data(k):
        return events[labels.index(k)]["data"]
    if not (labels[-1]=="complete" and data("complete")=="operator" and data("isolation")["passed"]
            and labels.index("motion")<labels.index("brief")<labels.index("policy")):
        raise ValueError("operator protocol")
    with (root/"audit").open() as f:
        rows = [json.loads(line) for line in f if '"lifecycle"' in line]
    report = evaluate(rows)
    life = {r["lifecycle"]["event"]:r["lifecycle"] for r in rows}
    tag = digest(root/"policy.zip")
    if (life["snapshot"]["sha256"] != digest(root/"snapshot") or
            life["task_reveal"]["reply"] != data("brief") or
            tag != data("policy")["sha256"] or not report["session_end"] or
            report["missing_first"] or any(r[0]["binding"]["policy"] != tag for r in report["cases"])):
        raise ValueError("frozen package or observation mismatch")
    duration = datetime.fromisoformat(events[-1]["time"])-datetime.fromisoformat(events[0]["time"])
    print(tag[:12],Counter(labels),duration.total_seconds())
    print(life["end_exploration"]["time_s"],life["end_exploration"]["tool_object_contact_s"])
    print([(a["reason"],a["score"],a.get("time_s")) for group in report["cases"] for a in group])


if __name__ == "__main__":
    check(Path(sys.argv[1]),*sys.argv[2:])
