"""Private post-run verification. Never run from a method or use to select a policy."""
import argparse
from collections import Counter
import hashlib
import math
import json
from pathlib import Path
from statistics import mean

from m4_eval import evaluate
from m4_formal import METHODS
from m4_lock import protocol, verify
from m4_package import digest
from m4_suite import select
from m4_tasks import brief
from vip_host import encode


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def trace_check(path):
    previous = "0"*64
    counts = Counter()
    with path.open() as stream:
        for record in map(json.loads,stream):
            tag = record.pop("digest")
            require(previous==record["prev"] and hashlib.sha256(encode(record).encode()).hexdigest()==tag,
                    "journal chain")
            previous = tag
            event = record["event"]
            if event=="isolation":
                require(record["data"]["passed"], "isolation")
            counts[event] += 1
    require(counts["isolation"]==1 and counts["tool"]<=20,"operator")
    return dict(counts)


def session(root,tag,entry,task,method):
    name = f"{entry}-{task}-{method}"
    directory = root/"sessions"/name
    status = json.loads((root/"sessions"/(name+".json")).read_text())
    suite,obj = select(root/"fixture",tag,entry,task)
    for f,h in status["hashes"].items():
        require(digest(directory/f)==h,"file changed "+name)
    rows = []
    audit = directory/"audit"
    if audit.exists():
        with audit.open() as stream:
            for line in stream:
                if line.startswith('{"lifecycle"'):
                    row = json.loads(line)["lifecycle"]
                    if row["event"]!="hold":
                        rows.append(row)
    result = dict(name=name,entry=entry,task=task,method=method,seconds=status["seconds"],
                  exit=status["code"],attempts=[],exploration_s=None,peak_lag_s=None)
    if not rows:
        require(status["code"]!=0,"missing audit")
        return result
    h = rows[0]
    require(h["suite_sha256"]==tag and h["asset"]==obj and h["entry"]==entry and
            h["task"]==task and h["seed"]==obj["seed"] and
            all(h[k]==suite[k] for k in ("cases","k","budget_s","profile")),"station mismatch")
    report = evaluate(dict(lifecycle=r) for r in rows)
    events = [r["event"] for r in rows]
    if "end_exploration" in events:
        result["exploration_s"] = rows[events.index("end_exploration")]["time_s"]
    result["peak_lag_s"] = max((r["peak_lag_s"] for r in rows if r["event"]=="clock"),default=None)
    if "deploy" in events:
        require(events.index("snapshot")<events.index("task_reveal")<events.index("freeze")<events.index("deploy"),
                "phase ordering")
        require(rows[events.index("task_reveal")]["reply"]["brief"]==brief(task),"task mismatch")
        world = directory/("snapshot" if method=="operator" else "frozen.json")
        require(digest(world)==rows[events.index("snapshot")]["sha256"],"snapshot mismatch")
        if method=="pin-ppo":
            require(digest(directory/"trained/world")==digest(world),"PIN estimate mismatch")
        package = directory/("policy.zip" if method=="operator" else "package.zip")
        sha = digest(package)
        result["policy"] = sha
        frozen = rows[events.index("freeze")]["binding"]
        require(frozen["policy"]==sha,"package mismatch")
        for group in report["cases"]:
            for a in group:
                require(a["binding"]==frozen,"retry mismatch")
                result["attempts"].append({k:v for k,v in a.items() if k!="binding"})
    if method=="operator" and (directory/"trace").exists():
        result["trace"] = trace_check(directory/"trace")
    for row in rows:
        if row["event"]=="reset":
            goal = row["goal"]
        elif row["event"]=="end_attempt":
            a = next(a for a in result["attempts"] if a["case"]==row["case"] and a["trial"]==row["trial"])
            w,x,y,z = row["object_quat_wxyz"]
            yaw = math.atan2(2*(w*z+x*y),1-2*(z*z+y*y))
            a["origin_mm"] = 1000*math.dist(row["object_xyz_m"][:2],goal[:2])
            a["yaw_err_deg"] = math.degrees(math.remainder(yaw-goal[2],2*math.pi))
            a["contact_s"] = row["tool_object_contact_s"]
    result["ended"] = report["session_end"]
    result["contact_s"] = [r["tool_object_contact_s"] for r in rows if r["event"]=="end_attempt"]
    return result


def summarize(rows, n):
    def average(seq):
        xs = [x for x in seq if x is not None]
        return mean(xs) if xs else None
    attempts = [a for r in rows for a in r["attempts"]]
    first = [a for a in attempts if a["trial"]==1]
    passed = {(r["entry"],r["task"],a["case"]) for r in rows for a in r["attempts"] if a["success"]}
    return dict(n=len(rows)*n,observed=len(first),first=sum(a["success"] for a in first),
                at_k=len(passed),first_score=average(a["score"] for a in first),
                first_origin_mm=average(a.get("origin_mm") for a in first),
                first_abs_yaw_deg=average(abs(a["yaw_err_deg"]) for a in first if "yaw_err_deg" in a),
                first_seconds=average(a.get("time_s") for a in first),
                reasons=dict(Counter(a["reason"] for a in attempts)),
                wall_s=sum(r["seconds"] for r in rows),
                exploration_s=average(r["exploration_s"] for r in rows),
                peak_lag_s=max((r["peak_lag_s"] or 0 for r in rows),default=0))


def main(args):
    plan = protocol(args.revision,args.panda,METHODS[0],METHODS[1:])
    tag = verify(args.root,args.receipt,plan)
    results = [session(args.root,tag,e,t,m) for e in plan["entries"] for t in plan["tasks"] for m in METHODS]
    summary = {}
    for method in METHODS:
        for task in plan["tasks"]:
            rows = [r for r in results if r["method"]==method and r["task"]==task]
            key = method+"-"+task
            summary[key] = summarize(rows,plan["cases"])
            print(key,summary[key])
    with args.out.open("x") as stream:
        json.dump(dict(results=results,summary=summary),stream,indent=2,allow_nan=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("receipt")
    p.add_argument("revision")
    p.add_argument("panda",type=Path)
    p.add_argument("out",type=Path)
    main(p.parse_args())
