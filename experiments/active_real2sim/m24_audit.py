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


def score(task, row, shape=None):
    xyz = np.asarray(row["object_xyz_m"], dtype=float)
    quat = np.asarray(row["object_quat_wxyz"], dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all() or not np.isclose(np.linalg.norm(quat), 1):
        raise ValueError("invalid final pose")
    w,x,y,z = quat / np.linalg.norm(quat)
    rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                         [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)]])
    boxes = [((-.1,.1),(.05,.1)), ((-.025,.025),(-.1,.05))]
    height = .04
    if shape is not None:
        w2, l2, half = shape.width/2, shape.length/2, shape.stem/2
        boxes = [((shape.offset-w2, shape.offset+w2), (l2-shape.bar,l2)),
                 ((-half, half), (-l2,l2-shape.bar))]
        height = shape.height
    target_area = sum((x1-x0)*(y1-y0) for (x0,x1),(y0,y1) in boxes)
    solids = [hull(np.array(list(itertools.product(*box, (-height/2,height/2)))) @ rotation.T
                   + xyz[:2]) for box in boxes]
    common = clip(*solids)
    footprint = sum(map(area, solids)) - area(common)
    targets = boxes if task == "pose" else [((-.12,.12),(-.12,.12))]
    inside = 0.
    for box in targets:
        target = hull(np.array(list(itertools.product(*box))) + [0,.12])
        inside += sum(area(clip(s, target)) for s in solids) - area(clip(common, target))
    denominator = footprint + target_area - inside if task == "pose" else footprint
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
    revision = ledger.get("code_revision")
    if (not isinstance(revision, str) or not revision.strip() or not isinstance(method, list)
            or len(method) != len(report["attempts"])):
        raise ValueError("missing code revision or attempt evidence")

    for attempt, entry in zip(report["attempts"], method):
        # The public stream is synchronous. Record every observation available
        # at deployment, including previous attempts, regardless of policy use.
        observations = [r["seq"] for r in report["requests"] if r.get("observed")
                        and r["response_line"] < attempt["deploy_line"]]
        seqs = entry.get("observation_seqs")
        if (not observations or seqs != observations or any(type(n) is not int for n in seqs)
                or type(entry.get("attempt")) is not int or entry["attempt"] != attempt["attempt"]):
            raise ValueError("method observations do not match target")

        binding = attempt["binding"]
        fields = {"policy", "weights", "world", "tools", "permissions", "feedback"}
        if (set(binding) != fields or binding["feedback"] not in ("closed_loop", "online_estimation")
                or any(not isinstance(v, str) or not v.strip() for v in binding.values())
                or any(binding[k] == "none" for k in ("policy", "tools", "permissions"))):
            raise ValueError("incomplete deployment binding")
        required = {v for key,v in binding.items() if key != "feedback" and v != "none"}
        if not isinstance(entry.get("artifacts"), dict) or not required <= entry["artifacts"].keys():
            raise ValueError("missing bound artifacts")

        costs = entry.get("costs")
        timings = {"development_wall_s", "program_wall_s", "selection_wall_s", "total_wall_s"}
        if (not isinstance(costs, dict) or not timings <= costs.keys()
                or type(costs.get("simulation_steps")) is not int
                or any(type(v) not in (int, float) or v < 0 or
                       (type(v) is float and not math.isfinite(v)) for v in costs.values())
                or any(costs[k] > costs["total_wall_s"] for k in timings)):
            raise ValueError("invalid method costs")
        if costs["simulation_steps"] and entry.get("simulation_artifact") not in entry["artifacts"]:
            raise ValueError("missing simulation evidence")
        for name, digest in entry["artifacts"].items():
            if name not in artifacts:
                raise ValueError(f"missing artifact {name}")
            # M26 uses the digest itself as the frozen artifact ID. M24
            # also allows symbolic names such as "policy-v1".
            if len(name) == 64 and all(c in "0123456789abcdef" for c in name) and name != digest:
                raise ValueError("artifact digest differs from frozen ID")
            if not checked(artifacts[name], digest):
                raise ValueError("empty artifact")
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
