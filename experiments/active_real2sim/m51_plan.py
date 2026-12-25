"""Evaluator-only P1.6 preregistration and development smoke test."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import mujoco
import numpy as np

import m51_heldout as held


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def protocol(panda):
    here = Path(__file__).parent
    return dict(version="m5.1-p1.6-v1", objects=100, seeds=[17, 43, 71],
                budgets_ms=[0, 10000, 30000], primary_ms=30000,
                bootstrap_seed=8916, draws=10000, equal_calls=32,
                panda=digest(panda.read_bytes()), fixture=digest(held.seal()),
                mujoco=mujoco.__version__, numpy=np.__version__,
                plan=digest((here / "M51_PLAN.md").read_bytes()),
                sources={p.name: digest(p.read_bytes()) for p in sorted(here.glob("m*.py"))})


def object_id(row):
    name = row["identity"].strip()
    if name.lower().endswith(".obj") and "/" in name:
        return name.rsplit("/", 1)[0]
    return name


def readiness(inventory, public):
    """Count trusted evaluator attestations only. Never count seeds or repetitions."""
    counts = dict(mesh=0, procedural=0)
    identities, geometries = set(), set()
    for row in [*public, *inventory]:
        identity, geometry = row["identity"], row["geometry"]
        if not isinstance(identity, str) or not identity.strip() or not re.fullmatch(
                "[0-9a-f]{64}", geometry):
            raise ValueError("invalid inventory")
    for row in public + [r for r in inventory if r.get("unseen") is not True]:
        identities.add(object_id(row))
        geometries.add(row["geometry"])
    for row in inventory:
        if row["identity"].strip().lower().endswith("_col.obj"):
            continue
        identity, geometry = object_id(row), row["geometry"]
        if (row.get("eligible") is not True or identity in identities
                or geometry in geometries):
            continue
        identities.add(identity)
        geometries.add(geometry)
        counts[row["kind"]] += 1
    missing = {kind: max(0, 50 - n) for kind, n in counts.items()}
    return dict(counts=counts, missing=missing, ready=not any(missing.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    check = modes.add_parser("check")
    check.add_argument("manifest", type=Path)
    for name in ("lock", "dry"):
        cmd = modes.add_parser(name)
        cmd.add_argument("path", type=Path)
        cmd.add_argument("panda", type=Path)
        if name == "dry":
            cmd.add_argument("pin")
            cmd.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "check":
        manifest = json.loads(args.manifest.read_bytes())
        result = readiness(manifest["inventory"], manifest["public"])
        if not result["ready"]:
            raise SystemExit(json.dumps(result))
        return json.dumps(result)
    spec = protocol(args.panda)
    blob = json.dumps(spec, sort_keys=True).encode()
    if args.mode == "lock":
        with args.path.open("xb") as stream:
            stream.write(blob)
        return digest(blob)
    if args.pin != digest(blob) or args.path.read_bytes() != blob:
        raise ValueError("protocol mismatch")
    return dry(args, spec)


def compare(rows, left, right, metrics):
    """Positive gain means lower loss on the right. One block per object."""
    result = {}
    paired = []
    for arm in (left, right):
        counts = dict.fromkeys(("ok", "accident", "timeout", "unattempted", "failed",
                                "retry", "calls"), 0)
        first = {}
        for row in rows:
            if row["arm"] != arm:
                continue
            for cost in ("calls", "observe_ms", "contact_ms", "fit_s"):
                counts[cost] = counts.get(cost, 0) + row.get(cost, 0)
            if row["retry"]:
                counts["retry"] += 1
                continue
            key = row["obj"], row["seed"]
            if key in first:
                raise ValueError("duplicate first attempt")
            status = row["status"]
            counts[status] += 1
            first[key] = [row[m] if status == "ok" else 100 for m in metrics]
        result[arm] = counts
        paired.append(first)
    a, b = paired
    if not a or a.keys() != b.keys():
        raise ValueError("incomplete pairs")
    blocks = []
    for obj in sorted({k[0] for k in a}):
        blocks.append(np.mean([np.subtract(a[k], b[k]) for k in sorted(a)
                               if k[0] == obj], axis=0))
    indices = np.random.default_rng(8916).integers(len(blocks), size=(10000, len(blocks)))
    sample = np.asarray(blocks)[indices].mean(axis=1)
    for i, metric in enumerate(metrics):
        result[metric] = dict(gain=float(np.mean(blocks, axis=0)[i]),
                              ci95=np.percentile(sample[:, i], [2.5, 97.5]).tolist())
    for x, y in (("property", "preview"), ("preview", "regret")):
        if x in metrics and y in metrics:
            label = "inconclusive"
            if result[x]["ci95"][0] > 0:
                if result[y]["ci95"][0] > 0:
                    label = "concordant"
                elif result[y]["ci95"][1] < 0:
                    label = "discordant"
            result[f"{x}_to_{y}"] = label
    return result


METRICS = ["property", "preview", "motion", "regret", "inversions"]


def predict(preview, mu, motion=None):
    """Toy final y in mm, without access to the evaluator row."""
    points = [cmd["points"][-1] for cmd in preview["commands"]]
    if points[0]["target"][2] > .1:
        return 0.
    drive = 1300 / (points[1]["frame"] - points[0]["frame"])
    if motion is not None:
        drive = np.linalg.norm(np.subtract(motion[-1]["joint_rad"],
                                           preview["initial_joint_rad"]))
    return float(20 * drive / mu)


def evaluate(cases, mu, reference):
    predicted, actual, errors = [], [], {}
    for case in cases:
        y = 1000 * case["truth"][-1]["xyz_wxyz"][1]
        forecast = predict(case["preview"], mu)
        diagnostic = predict(case["preview"], mu, case["motion"])
        errors[case["stratum"]] = [min(100., abs(y - p)) for p in (forecast, diagnostic)]
        if case["stratum"] in ("iid", "direction", "speed", "region"):
            predicted.append(abs(forecast - 40))
            actual.append(abs(y - 40))
    pairs = [(i, j) for i in range(len(actual)) for j in range(i)]
    losses = [0.5 if predicted[i] == predicted[j] else
              float((predicted[i] < predicted[j]) != (actual[i] < actual[j]))
              for i, j in pairs if actual[i] != actual[j]]
    preview, motion = np.mean(list(errors.values()), axis=0)
    return dict(property=min(100., 100 * abs(mu / reference - 1)), preview=preview,
                motion=motion, strata=errors,
                regret=min(100., actual[np.argmin(predicted)] - min(actual)),
                inversions=100 * sum(losses) / len(losses) if losses else 0.)


def fit(arm, group, observations, seed, calls):
    grid = np.linspace(.22, .60, calls)
    target = .45 if group == "system" else .4
    if arm == "post" and len(observations):
        target = np.median(observations) if group == "system" else observations.mean()
    best = grid[np.argmin((grid - target) ** 2)]
    if arm == "random":
        return np.random.default_rng(seed).uniform(.22, .60)
    return .41 if arm == "default" else best


def allocate(group, budget, seed, reference, cap):
    from time import perf_counter

    # Synthetic probe stream, never exposed to the pre-interaction fit.
    probes = np.random.default_rng(seed).normal(reference, .15, budget // 1000)
    replacements = dict(oracle=reference, plus10=1.1 * reference, plus30=1.3 * reference)
    arms = ["pre", "post"]
    if group == "method":
        arms.extend(["default", "random", *replacements])
    for arm in arms:
        observations = probes if arm == "post" else []
        calls = cap if group == "equal" else (64 if len(observations) else 16)
        start = perf_counter()
        estimate = fit(arm, group, observations, seed, calls)
        elapsed = perf_counter() - start
        yield dict(arm=arm, seed=seed, status="ok", retry=False,
                   mu=replacements.get(arm, estimate), calls=calls, fit_s=elapsed,
                   observe_ms=0, contact_ms=1000 * len(observations))


def inject_faults(rows):
    faults = [dict(r) for r in rows]
    post = [r for r in faults if r["arm"] == "post"]
    faults.append(dict(post[0], retry=True))
    for row, status in zip(post, ("accident", "timeout", "unattempted")):
        row.update(status=status)
        if status == "unattempted":
            row.update(calls=0, contact_ms=0, fit_s=0)
        for key in METRICS + ["strata"]:
            del row[key]
    return faults


def dry(args, spec):
    from types import SimpleNamespace
    from m5_geometry import Fixture

    args.out.mkdir(mode=0o700)
    audit = held.replay(held.seal(), spec["fixture"], args.panda)
    rejected = [r["last_frame"] for r in audit if r["status"] == "failed"]
    if rejected != [1500, 1500] or any((r["status"] == "failed") !=
                                      (r["stratum"] == "rejection") for r in audit):
        raise ValueError("unexpected fixture failure")
    report = dict(pin=args.pin, rejected=rejected, ledger=[])
    objects = {}
    for obj, seed, split in (("dev", 24, "dev"), ("surrogate", 91, "unseen")):
        rig = Fixture(SimpleNamespace(panda=args.panda, seed=seed, split=split,
                                      mesh=None, scale=1., bullet=False))
        objects[obj] = rig.friction
    for group in ("method", "system", "equal"):
        for budget in spec["budgets_ms"]:
            rows = []
            for obj, reference in objects.items():
                cases = [r for r in audit if r["split"] == obj and r["status"] != "failed"]
                for seed in spec["seeds"]:
                    for row in allocate(group, budget, seed, reference, spec["equal_calls"]):
                        row.update(obj=obj, group=group, budget_ms=budget)
                        row.update(evaluate(cases, row["mu"], reference))
                        rows.append(row)
            report["ledger"].extend(rows)
            for arm in sorted({r["arm"] for r in rows} - {"post"}):
                report[f"{group}/{budget}/{arm}-post"] = compare(rows, arm, "post", METRICS)
            if group == "equal" and budget == spec["primary_ms"]:
                faults = inject_faults(rows)
                report["fault_rows"] = faults
                report["faults"] = compare(faults, "pre", "post", METRICS)
    with (args.out / "private.json").open("x") as stream:
        json.dump(report, stream, allow_nan=False)
    return len(report["ledger"])


if __name__ == "__main__":
    print(main())
