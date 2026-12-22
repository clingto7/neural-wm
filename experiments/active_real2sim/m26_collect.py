"""Private collector. Run only after both method processes exit."""
import argparse
import hashlib
import json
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
            with ledger.open("x") as f:
                json.dump(data, f)
            digest = hashlib.sha256(ledger.read_bytes()).hexdigest()
        else:
            digest = args.receipt[i]
        files = {p.name: p for p in (run / "artifacts").iterdir()}
        report = verify(target, ledger, digest, files, 1)
        manifest = json.loads(ledger.read_bytes())
        trace = (run / "trace.jsonl").read_bytes()
        if hashlib.sha256(trace).hexdigest() != manifest["trace_sha256"]:
            raise ValueError("method trace digest mismatch")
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
            print(digest)
    if not sealing:
        if (set(modes) not in ({"program", "operator"}, {"program", "captured"})
                or len(set(revisions)) != 1):
            raise ValueError("expected different methods at the same revision")
        matched(*reports)
        print(json.dumps(reports, allow_nan=False))


if __name__ == "__main__":
    main()
