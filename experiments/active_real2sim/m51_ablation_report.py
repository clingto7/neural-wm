"""Evaluator only. Read audits after script results have been sealed."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from m51_ablation import ARMS, BLOCK, BUDGETS, SEEDS, digest, freeze, plan, read


def curve(rows):
    by_key = {}
    for row in rows:
        key = row["seed"], row["budget_ms"], row["arm"]
        if key in by_key or row["actor"] != "script":
            raise ValueError("duplicate or mixed actor")
        by_key[key] = dict(row, status="failed" if row.get("failure") else "ok")
    return [by_key.get((seed, budget, arm), dict(seed=seed, budget_ms=budget,
                                                arm=arm, actor="script", status="missing"))
            for seed in SEEDS for budget in BUDGETS for arm in ARMS]


def pairs(rows, skipped=None):
    references = {
        "B": ("A",), "C": ("B",), "D": ("C",), "E": ("C",), "F": ("C", "D", "E"),
        "G": ("F", "observe", "script", "random", "traditional"), "traditional": ("C",),
    }
    records = {(r["seed"], r["budget_ms"], r["arm"]): r for r in rows}
    out = []
    for (seed, budget, arm), right in records.items():
        for ref in references.get(arm, ()):
            left = records[seed, budget, ref]
            pair = dict(seed=seed, budget_ms=budget, contrast=f"{arm}-{ref}")
            reason = next((r["status"] for r in (left, right) if r["status"] != "ok"), None)
            reason = reason or next((k for k in ("panda", "code", "menu_sha256")
                                     if left[k] != right[k]), None)
            if reason:
                if skipped is not None:
                    skipped.append(dict(pair, reason=reason))
                continue
            pair["delta_wall_s"] = right["wall_s"]-left["wall_s"]
            if "mu_error_pct" in left and "mu_error_pct" in right:
                pair["delta_mu_pp"] = right["mu_error_pct"]-left["mu_error_pct"]
            out.append(pair)
    return out


def validate(row):
    if (row["block"] != BLOCK or row["seed"] not in SEEDS or row["budget_ms"] not in BUDGETS
            or type(row["frame"]) is not int or not 0 <= row["frame"] <= row["budget_ms"]
            or not isinstance(row["used"], list) or not 0 <= row["wall_s"] < float("inf")):
        raise ValueError("incompatible development record")


def external(folder):
    row = read(folder)
    validate(row)
    path = (folder/row["artifact"]).resolve()
    if (row["issue"] not in (81, 84) or row["actor"] not in ("script", "online_agent")
            or not isinstance(row.get("arm"), str) or not row["arm"].strip()
            or not path.is_relative_to(folder.resolve()) or digest(path) != row["sha256"]):
        raise ValueError("invalid external freeze")
    return dict(row, source=str(folder.resolve()), comparable=False)


def diagnose(row, truth, end):
    result = dict(row, contact_ms=end["contact_ticks"], actual_ms=end["frame"])
    if end["frame"] != row["frame"]:
        result.setdefault("failure", "audit frame mismatch")
    if not result.get("failure") and "world" in row["used"]:
        result.update(truth_mu=truth, mu_error_pct=100*abs(row["mu"]-truth)/truth)
    return result


def summary(folder, seed, budget, arm):
    row = read(folder)
    validate(row)
    if (row["seed"], row["budget_ms"], row["arm"]) != (seed, budget, arm):
        raise ValueError("misplaced result")
    expected = plan(arm, budget)
    if row["allowed"] != expected or list(dict.fromkeys(row["used"])) != expected:
        row.setdefault("failure", "tool trace mismatch")
    for key in ("estimate", "tops", "actions", "replies"):
        row.pop(key, None)
    audit = folder/"station.audit"
    row.update(source=str(folder.resolve()), sha256=digest(folder/"result.json"))
    if row.get("failure") and not audit.exists():
        return row
    checksum = hashlib.sha256()
    events = []
    with audit.open("rb") as f:
        for line in f:
            checksum.update(line)
            if line.startswith(b'{"lifecycle":'):
                events.append(json.loads(line)["lifecycle"])
    row["audit_sha256"] = checksum.hexdigest()
    if not events and row.get("failure"):
        return row
    session, = [e for e in events if e["event"] == "session"]
    if (session["fixture"], session["profile"], session["split"], session["asset"]["generator"],
            session["seed"], session["engine"], session["budget_s"]) != (
            "m5.1", "B", "dev", "notched-1", 24, "mujoco", max(1, budget)/1000):
        raise ValueError("unmatched station")
    ends = [e for e in events if e["event"] == "end_exploration"]
    if not ends and row.get("failure"):
        return row
    end, = ends
    return diagnose(row, session["friction"], end)


def aggregate(rows):
    points = {}
    for row in rows:
        # Never pool runs made with different menus, assets or script versions.
        key = tuple(row.get(k) for k in ("arm", "budget_ms", "code", "menu_sha256", "panda"))
        if row["status"] != "missing":
            points.setdefault(key, []).append(row)
    result = []
    for (arm, budget, code, menu, panda), group in points.items():
        failed = sum(r["status"] == "failed" for r in group)
        point = dict(arm=arm, budget_ms=budget, code=code, menu_sha256=menu, panda=panda,
                     seeds=[r["seed"] for r in group], failed=failed, n=len(group))
        for metric in ("wall_s", "total_s", "actual_ms", "contact_ms", "mu_error_pct"):
            if all(metric in r for r in group):
                point[metric+"_mean"] = mean(r[metric] for r in group)
        result.append(point)
    return result


def build(root, seeds, imports):
    records = []
    for seed in seeds:
        for budget in BUDGETS:
            for arm in ARMS:
                folder = root/f"{seed}-{budget}"/arm
                if not folder.exists():
                    continue
                try:
                    record = summary(folder, seed, budget, arm)
                except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                    # Only the assigned coordinates are trusted after verification fails.
                    record = dict(seed=seed, budget_ms=budget, arm=arm, actor="script",
                                  source=str(folder), failure=f"{type(exc).__name__}: {exc}")
                records.append(record)
    rows = curve(records)
    extra = [external(path) for path in imports]
    skipped = []
    return dict(block=BLOCK, rows=rows, pairs=pairs(rows, skipped), skipped=skipped,
                curve=aggregate(rows), external=extra,
                missing_external=sorted({81, 84}-{r["issue"] for r in extra}),
                missing=["heldout_pose", "deployment", "equal_compute", "formal_blind"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=[17])
    parser.add_argument("--external", type=Path, action="append", default=[])
    args = parser.parse_args()
    index = build(args.root, args.seeds, args.external)
    args.output.mkdir()
    freeze(args.output, index)
    for r in index["rows"]:
        if r["status"] != "missing":
            print(*(r.get(k) for k in ("seed", "budget_ms", "arm", "status", "actual_ms",
                                       "index", "contact_ms", "mu", "gain_m", "wall_s")))
