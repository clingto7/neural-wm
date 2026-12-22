"""Private collector. Run only after both method processes exit."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from m24_audit import verify


def matched(a, b):
    for field in ("fixture", "protocol", "seed", "profile", "task", "budget_s"):
        if a["session"][field] != b["session"][field]:
            raise ValueError(f"unmatched {field}")
    for left, right in zip(a["resets"], b["resets"]):
        if left["xy_m"] != right["xy_m"]:
            raise ValueError("unmatched reset")
    # A safety termination can leave an arm with fewer resets.


def check_execution(rows, *, disconnected=False):
    """Check trusted runner evidence before accepting each policy action."""
    deploy = pending = None
    iterations = 0
    for row in rows:
        event, data = row["event"], row["data"]
        if event == "request" and data["op"] == "deploy":
            if deploy:
                raise ValueError("multiple deployments in one M26 trial")
            deploy = data
            old = b"one public sense and one validated trajectory or sense per phase"
            limits = {hashlib.sha256(old).hexdigest():1}
            for n in range(1,9):
                rule = f"{n} frozen steps, each public sense then validated trajectory or sense"
                limits[hashlib.sha256(rule.encode()).hexdigest()] = n
            if data["permissions"] not in limits:
                raise ValueError("unknown runtime permissions")
            limit = limits[data["permissions"]]
        elif deploy:
            if event == "failure" and disconnected and pending=="output":
                # A failed sandbox produced no action. Retain the failed attempt.
                pending = None
            if event == "code":
                iterations += 1
                if (iterations > limit or pending is not None or
                        hashlib.sha256(data.encode()).hexdigest()!=deploy["policy"]):
                    raise ValueError("policy changed or exceeded frozen horizon")
                pending = "output"
            elif event == "stdout":
                if pending != "output":
                    raise ValueError("unbound program output")
                action = json.loads(data)
                action.pop("note",None)
                pending = None if action == {"op":"sense"} else action
            elif event == "request" and data["op"]=="trajectory":
                if pending != data:
                    raise ValueError("trajectory differs from frozen program output")
                pending = None
    if pending is not None or (deploy and not iterations):
        raise ValueError("incomplete frozen execution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["seal", "compare"])
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--receipt", action="append", default=[])
    args = parser.parse_args()
    sealing = args.command == "seal"
    if len(args.paths) != (2 if sealing else 4) or len(args.receipt) != (0 if sealing else 2):
        parser.error("seal RUN TARGET; compare RUN TARGET RUN TARGET --receipt SHA --receipt SHA")
    reports = []
    modes = []
    revisions = []
    for i, (run, target) in enumerate(zip(args.paths[::2], args.paths[1::2])):
        ledger = run / "ledger.json"
        if sealing:
            data = json.loads((run / "method.json").read_bytes())
            data["target_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
            raw = json.dumps(data).encode()
            digest = hashlib.sha256(raw).hexdigest()
        else:
            digest = args.receipt[i]
        files = {p.name: p for p in (run / "artifacts").iterdir()}
        with tempfile.TemporaryDirectory() as tmp:
            candidate = ledger
            if sealing:
                candidate = Path(tmp)/"candidate"
                candidate.write_bytes(raw)
            report = verify(target, candidate, digest, files, 1)
            manifest = json.loads(candidate.read_bytes())
        trace = (run / "trace.jsonl").read_bytes()
        if hashlib.sha256(trace).hexdigest() != manifest["trace_sha256"]:
            raise ValueError("method trace digest mismatch")
        disconnected = any(a["reason"]=="stream_closed" for a in report["attempts"])
        check_execution(map(json.loads, trace.splitlines()), disconnected=disconnected)
        # Compare host and target transcripts, including rejected station calls.
        observed = [(r["event"], r["data"]) for r in map(json.loads, trace.splitlines())
                    if r["event"] in ("request", "reply")]
        expected = []
        with target.open() as stream:
            for row in map(json.loads, stream):
                event = row.get("event")
                if event == "request":
                    expected.append(("request", json.loads(row["data"])))
                elif event in ("response", "rejected", "aborted"):
                    expected.append(("reply", row["data"]))
        if observed != expected:
            raise ValueError("method/target transcript mismatch")
        modes.append(manifest["mode"])
        revisions.append(manifest["code_revision"])
        reports.append(dict(report, mode=manifest["mode"]))
        if sealing:
            with ledger.open("xb") as f:
                f.write(raw)
            print(digest)
    if not sealing:
        if (set(modes) not in ({"program", "operator"}, {"program", "captured"})
                or len(set(revisions)) != 1):
            raise ValueError("expected different methods at the same revision")
        matched(*reports)
        print(json.dumps(reports, allow_nan=False))


if __name__ == "__main__":
    main()
