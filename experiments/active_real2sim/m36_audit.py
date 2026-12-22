"""Private offline check after operator exit. Read station audit from stdin."""
import hashlib
import json
from pathlib import Path
import sys

from m36 import verify
from vip_host import encode


def compare(public, audit):
    public = iter(public)
    steps = count = 0
    sha = hashlib.sha256()
    for line in audit:
        sha.update(line.encode())
        row = json.loads(line)
        if row["event"] == "execution":
            steps += 1
            continue
        event, data = next(public, (None, None))
        if (row["seq"] != count//2 or
                (event, row["event"]) != (("request","request") if count%2==0 else ("reply","response"))
                or data != (json.loads(row["data"]) if event=="request" else row["data"])):
            raise ValueError("unmatched station record")
        count += 1
    if next(public,None) is not None or not count or count%2 or steps != 14600:
        raise ValueError("incomplete or over-budget trial")
    return dict(steps=steps, exchanges=count//2, target_sha256=sha.hexdigest())


def check(trace, audit):
    frozen = json.loads(trace.with_suffix(".frozen").read_text())
    verify(frozen)
    state = dict(digest="0"*64, updates=[], tools=[])
    def public():
        with trace.open() as stream:
            for line in stream:
                row = json.loads(line)
                sha = row.pop("digest")
                if row["prev"]!=state["digest"] or sha!=hashlib.sha256(encode(row).encode()).hexdigest():
                    raise ValueError("trace chain mismatch")
                state["digest"] = sha
                event, data = row["event"], row["data"]
                if event=="tool":
                    state["tools"].append(data["tool"])
                elif event=="update":
                    state["updates"].append(data)
                elif event in ("request","reply"):
                    yield event,data
                elif event in ("preflight","versions","frozen","complete"):
                    state[event] = data
                elif event=="failure":
                    raise ValueError("failed trial")
    result = compare(public(), audit)
    if (not state["preflight"]["passed"] or state["complete"] not in ("trial","single")
            or state["tools"].count("push")!=2 or len(state["tools"])>20
            or state["updates"]!=frozen["history"] or state.get("versions")!=frozen.get("versions")
            or state["frozen"]!=frozen["sha256"] or frozen["models"]!=state["updates"][-1]["result"]["models"]):
        raise ValueError("unbound estimates")
    return dict(result, receipt=state["frozen"], trace=state["digest"], tools=state["tools"])


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1]),sys.stdin)))
