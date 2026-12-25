"""Public notched-1 development scripts only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

ARMS = (*"ABCDEFG", "observe", "random", "script", "traditional")


def plan(arm, budget):
    if arm not in ARMS or budget < 0:
        raise ValueError("invalid arm or frame budget")
    tools = ["sense"]
    if arm in (*"BCDEFG", "traditional"):
        tools.append("world")
    if budget >= 5600 and arm != "observe":
        if arm in ("D", "F", "G", "traditional"):
            tools.append("sensitivity")
        if arm in ("E", "F", "G"):
            tools.append("disagreement")
        if arm == "G":
            tools.append("optimize")
        tools.append("control")
        if arm in "CDEFG" or arm == "traditional":
            tools.append("video")
    return tools


def select(arm, rows, seed):
    indices = range(len(rows))
    if arm == "random":
        return random.Random(seed).choice(indices)
    if arm == "traditional":
        return max(indices, key=lambda i: rows[i]["sensitivity"])
    if arm == "G":
        return max(indices, key=lambda i: rows[i]["sensitivity"] * rows[i]["disagreement"])
    first = rows[0]
    if arm in "DEF":
        accept = ((arm in "DF" and first["sensitivity"] >= 2)
                  or (arm in "EF" and first["disagreement"] >= 2))
        if not accept:
            return 1
    return 0


def run(client, arm, budget, seed, menu, panda):
    start = time.monotonic()
    allowed = plan(arm, budget)
    used = []
    row = dict(arm=arm, budget_ms=budget, seed=seed, allowed=allowed, used=used, frame=0)

    def invoke(tool, fn, *args):
        if tool not in allowed:
            raise ValueError("disabled tool")
        used.append(tool)
        return fn(*args)

    try:
        obs = invoke("sense", client.call, "sense")
        if obs["frame"] != 0:
            raise ValueError("expected fresh reset")
        if "world" in allowed:
            import m51_scene
            base = invoke("world", m51_scene.estimate, obs, panda)
            row["estimate"] = base
            row["mu"] = base["belief"]["values"]["table_friction"]
        if "control" in allowed:
            probe(row, client, menu, panda, invoke)
    except (ValueError, RuntimeError, EOFError) as exc:
        row["failure"] = str(exc) or type(exc).__name__
    row["wall_s"] = time.monotonic()-start
    return row


def probe(row, client, menu, panda, invoke):
    import m32
    import m51_diagnostics as diag
    import m51_disagreement as diff
    import m51_search as search

    arm, allowed = row["arm"], row["allowed"]
    if any(actions[-1]["points"][-1]["frame"] > row["budget_ms"] for actions in menu):
        raise ValueError("over budget")
    if "video" in allowed:
        base = row["estimate"]
        members = dict(base=base, rough=dict(base, belief=m32.update(
            base["belief"], {"table_friction": .9})))
    scores = row["scores"] = [{} for _ in menu]
    forecasts = {}
    for i, actions in enumerate(menu):
        if i and arm not in ("G", "traditional"):
            break
        if "sensitivity" in allowed:
            result = invoke("sensitivity", diag.candidate, base, actions, panda,
                            {"table_friction": .1})
            scores[i].update(sensitivity=result["singular"][0], local_valid=result["local_valid"])
        if "disagreement" in allowed:
            result, forecasts[i] = invoke("disagreement", diff.candidate, members,
                                         actions, panda, [5200, 5600], dict.fromkeys(members, 0.))
            scores[i]["disagreement"] = result["score"]
    args = arm, scores, row["seed"]
    index = invoke("optimize", select, *args) if arm == "G" else select(*args)
    actions = menu[index]
    row.update(index=index, actions=actions)
    tops = invoke("control", search.execute, client, actions, row)
    row["tops"] = tops
    if "video" in allowed:
        def fit():
            videos = forecasts.get(index)
            if videos is None:
                videos = {k: diff._preview(v, actions, panda, [5200, 5600])
                          for k, v in members.items()}
            observed = np.stack([diff._image(t, base["world"]) for t in tops])
            return search.evaluate(videos, observed)

        row.update(invoke("video", fit))
        row["estimate"] = members[row["selected"]]
        row["mu"] = row["estimate"]["belief"]["values"]["table_friction"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(folder, row):
    path = folder/"result.json"
    with path.open("x") as f:
        json.dump(row, f, allow_nan=False)
    with (folder/"sha256").open("x") as f:
        f.write(digest(path))


def read(folder):
    path = folder/"result.json"
    if digest(path) != (folder/"sha256").read_text():
        raise ValueError("changed freeze")
    return json.loads(path.read_text())


SEEDS = (17, 43, 71)
BUDGETS = (0, 10000, 30000)
BLOCK = "m5.1/B/dev/notched-1/24/mujoco"


def collect(root, source, seed, budget):
    from target_client import TargetClient

    if seed not in SEEDS or budget not in BUDGETS:
        raise ValueError("outside development plan")
    panda = Path(os.environ["M4_PANDA"])
    here = Path(__file__).resolve().parent
    candidates = json.loads(source.read_text())["rows"]
    menu = [r["actions"] for r in candidates if not r.get("failure")]
    if len(menu) != 3 or any([p["frame"] for a in actions for p in a["points"]]
                             != [1800, 3600, 4400, 5200, 5600] for actions in menu):
        raise ValueError("expected #80 fixed menu")
    folder = root/f"{seed}-{budget}"
    folder.mkdir()
    order = list(ARMS)
    random.Random(seed).shuffle(order)
    for arm in order:
        work = folder/arm
        work.mkdir()
        audit = work/"station.audit"
        cmd = [sys.executable, "-B", str(here/"m5_station.py"), "--version", "m5.1",
               "--profile", "B", "--split", "dev", "--seed", "24", "--panda", str(panda),
               "--budget-s", str(max(1, budget)/1000), "--audit", str(audit)]
        start = time.monotonic()
        with (work/"station.log").open("x") as log, subprocess.Popen(
                cmd, cwd=work, stdin=-1, stdout=-1, stderr=log, text=True) as proc:
            try:
                row = run(TargetClient(proc.stdout, proc.stdin), arm, budget, seed, menu, panda)
            finally:
                proc.stdin.close()
                proc.stdout.read()
        if proc.returncode:
            row["failure"] = f"station exit {proc.returncode}"
        row.update(block=BLOCK, actor="script", menu_sha256=digest(source),
                   panda=digest(panda), code=digest(Path(__file__)), total_s=time.monotonic()-start)
        freeze(work, row)
        print(seed, budget, arm, row["frame"], row.get("failure"), row["used"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--menu", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    args = parser.parse_args()
    root = args.root.resolve()
    for budget in args.budgets:
        collect(root, args.menu, args.seed, budget)


if __name__ == "__main__":
    main()
