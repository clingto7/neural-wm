"""Private, offline evaluator for m24.1. No target or method callbacks."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


def cross(a, b):
    return a[0]*b[1] - a[1]*b[0]


def hull(points):
    def chain(vertices):
        out = []
        for p in vertices:
            while len(out) >= 2 and cross(out[-1]-out[-2], p-out[-1]) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]
    points = np.array(sorted(set(map(tuple, points))))
    return chain(points) + chain(points[::-1])


def clip(poly, boundary):
    for a, b in zip(boundary, boundary[1:] + boundary[:1]):
        result = []
        for p, q in zip(poly, poly[1:] + poly[:1]):
            u, v = cross(b-a, p-a), cross(b-a, q-a)
            if u >= 0:
                result.append(p)
            if (u < 0) != (v < 0):
                result.append(p + (q-p)*(u/(u-v)))
        poly = result
    return poly


def area(poly):
    return abs(sum(cross(p, q) for p, q in zip(poly, poly[1:] + poly[:1])))/2


def score(task, row):
    xyz = np.asarray(row["object_xyz_m"], dtype=float)
    quat = np.asarray(row["object_quat_wxyz"], dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all() or not np.isclose(np.linalg.norm(quat), 1):
        raise ValueError("invalid final pose")
    w,x,y,z = quat / np.linalg.norm(quat)
    rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                         [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)]])
    boxes = [((-.1,.1),(.05,.1)), ((-.025,.025),(-.1,.05))]
    solids = [hull(np.array(list(itertools.product(*box, (-.02,.02)))) @ rotation.T
                   + xyz[:2]) for box in boxes]
    common = clip(*solids)
    footprint = sum(map(area, solids)) - area(common)
    targets = boxes if task == "pose" else [((-.12,.12),(-.12,.12))]
    inside = 0.
    for box in targets:
        target = hull(np.array(list(itertools.product(*box))) + [0,.12])
        inside += sum(area(clip(s, target)) for s in solids) - area(clip(common, target))
    denominator = footprint + .0175 - inside if task == "pose" else footprint
    return float(min(1., max(0., inside/denominator)))


def evaluate(rows, k):
    if k < 1:
        raise ValueError("K must be positive")
    session = None
    attempts, resets, requests = [], [], {}
    exploration = dict(reason="incomplete", time_s=0.)
    active = exploration
    ended = False
    for line_number, record in enumerate(rows, 1):
        if ended:
            raise ValueError("records after session_end")
        if "lifecycle" not in record:
            seq, event, data = record["seq"], record["event"], record["data"]
            if event == "request":
                if seq in requests:
                    raise ValueError("duplicate request")
                try:
                    op = json.loads(data)["op"]
                except (ValueError, KeyError, TypeError, IndexError):
                    op = "invalid"
                requests[seq] = dict(seq=seq, op=op, execution_ticks=0,
                                     phase_attempt=len(attempts), request_line=line_number)
            elif event == "response":
                requests[seq]["response_line"] = line_number
                requests[seq]["observed"] = (isinstance(data, dict) and
                                              any(key in data for key in ("top","wrist","samples","encoder")))
            elif event in ("rejected", "aborted"):
                requests[seq]["error"] = data
            elif event == "execution":
                requests[seq]["execution_ticks"] += 1
                if active is not None:
                    active["time_s"] = data["time_s"]
            continue
        row = record["lifecycle"]
        event = row["event"]
        if event == "session":
            if session or row["fixture"] != "m24.1" or row["task"] not in ("pose", "region"):
                raise ValueError("unsupported session")
            session = row
        elif event == "reset":
            resets.append(row)
        elif event == "deploy":
            if active is not None or row["attempt"] != len(attempts)+1:
                raise ValueError("unexpected deployment")
            active = dict(attempt=row["attempt"], deploy_line=line_number,
                          binding=row["binding"], reason="incomplete",
                          time_s=row["time_s"], score=None, success=False)
            attempts.append(active)
        elif event in ("end_attempt", "end_exploration"):
            if (active is None or row["attempt"] != len(attempts)
                    or (event == "end_exploration") != (active is exploration)):
                raise ValueError("unexpected end")
            active.update(row)
            if event == "end_attempt":
                task = session["task"]
                value = score(task, row)
                active.update(score=value, success=row["reason"] == "stopped" and
                              value >= {"pose":.8, "region":.95}[task] - 1e-12)
            active = None
        elif event == "session_end":
            ended = True
    if not session:
        raise ValueError("missing session")
    first = next((a["attempt"] for a in attempts if a["success"]), None)
    return dict(session=session, session_end=ended, exploration=exploration, resets=resets,
                requests=list(requests.values()), attempts=attempts, k=k,
                first_success_rate=int(first == 1), success_at_k=int(first is not None and first <= k),
                first_success_attempt=first, deployment_s=sum(a["time_s"] for a in attempts),
                reset_wall_s=sum(r["wall_s"] for r in resets),
                exploration_accident_rate=int(exploration["reason"] in ("drop","safety")))


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"digest mismatch for {path.name}")
    return data


def replay(audit, expected, k):
    data = checked(audit, expected)
    lines = data.splitlines()
    partial = False
    if lines and not data.endswith(b"\n"):
        try:
            json.loads(lines[-1])
        except (UnicodeDecodeError, json.JSONDecodeError):
            lines.pop()
            partial = True
    report = evaluate(map(json.loads, lines), k)
    return dict(report, partial_last_record=partial, target_sha256=expected, method=None)


def verify(audit, manifest, trusted_digest, artifacts, k):
    ledger = json.loads(checked(manifest, trusted_digest))
    report = replay(audit, ledger["target_sha256"], k)
    method = ledger["method"]
    if not ledger["code_revision"] or len(method) != len(report["attempts"]):
        raise ValueError("missing code revision or attempt evidence")

    for attempt, entry in zip(report["attempts"], method):
        observations = {r["seq"] for r in report["requests"] if r.get("observed")
                        and r["response_line"] < attempt["deploy_line"]}
        binding = attempt["binding"]
        required = {v for key,v in binding.items() if key != "feedback" and v != "none"}
        if (entry["attempt"] != attempt["attempt"] or not required <= entry["artifacts"].keys()
                or not set(entry["observation_seqs"]) <= observations):
            raise ValueError("method evidence does not match target")
        costs = entry["costs"]
        if type(costs.get("simulation_steps")) is not int or any(
                not math.isfinite(v) or v < 0 for v in costs.values()):
            raise ValueError("invalid method costs")
        if costs["simulation_steps"] and entry.get("simulation_artifact") not in entry["artifacts"]:
            raise ValueError("missing simulation evidence")
        for name, digest in entry["artifacts"].items():
            if name not in artifacts:
                raise ValueError(f"missing artifact {name}")
            checked(artifacts[name], digest)
    return dict(report, code_revision=ledger["code_revision"], method=method,
                ledger_sha256=trusted_digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--trusted-sha256", required=True,
                        help="independent operator digest of ledger, or target bytes in replay mode")
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--artifact", action="append", default=[], metavar="ID=PATH")
    parser.add_argument("--k", type=int, default=2)
    args = parser.parse_args()
    if args.ledger:
        files = dict(s.split("=", 1) for s in args.artifact)
        result = verify(args.audit, args.ledger, args.trusted_sha256,
                        {key: Path(path) for key,path in files.items()}, args.k)
    else:
        result = replay(args.audit, args.trusted_sha256, args.k)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
