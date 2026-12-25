"""Finite contact search from a fresh M5.1 public reset."""
import json
import os
from pathlib import Path
import time
from tempfile import TemporaryDirectory

import numpy as np


def candidates(world, workspace_m, offsets=(0.,), *,
               motions=((1, .032), (0, .022), (2, .032), (-1, .022))):
    """Sample (quarter turns from +x, penetration past visible edge in m)."""
    lo, hi = np.asarray(workspace_m)
    origin = np.asarray(world["origin_m"])
    boxes = np.asarray(world["boxes_m"])
    low = max(lo[2]+.006, origin[2]+.033)
    grid = []
    for turns, travel in motions:
        axis = turns % 2
        cross = 1-axis
        sign = 1 if turns % 4 < 2 else -1
        left, right = boxes[:, cross].min(), boxes[:, cross+3].max()
        for fraction in offsets:
            dx = (left+right + fraction*(right-left))/2
            strip = boxes[(boxes[:, cross] <= dx) & (dx <= boxes[:, cross+3])]
            if not len(strip):
                continue
            edge = (strip[:, axis].min() if sign > 0 else strip[:, axis+3].max())
            path = [(1800, -.04, .19), (3600, -.04, low), (4400, -.01, low),
                    (5200, travel*2/3, low), (5600, travel, low)]
            points = []
            for t, distance, height in path:
                xyz = origin.astype(float)
                xyz[axis] += edge + sign*distance
                xyz[cross] += dx
                xyz[2] = height
                if np.any(xyz < lo) or np.any(xyz > hi):
                    break
                points.append(dict(frame=t, target=[*xyz.tolist(), 0, 1, 0, 0]))
            else:
                grid.append([dict(op="trajectory", level="L1", points=batch)
                             for batch in (points[:1], points[1:2], points[2:4], points[4:])])
    return grid


def choose(rows, objective, seed=80):
    """Maximize a row metric or callable over feasible previews only."""
    feasible = [i for i, row in enumerate(rows) if not row.get("failure")]
    index = None
    if feasible:
        if objective == "random":
            index = int(np.random.default_rng(seed).choice(feasible))
        elif objective == "fixed":
            index = feasible[0]
        else:
            score = objective if callable(objective) else lambda row: row[objective]
            index = max(feasible, key=lambda i: score(rows[i]))
    return dict(index=index, preview_s=sum(r["wall_s"] for r in rows),
                failed=len(rows)-len(feasible))


def evaluate(videos, observed):
    from m51_disagreement import errors

    def at(i):
        return errors({k: v[i] for k, v in videos.items()}, observed[i])

    first = at(0)
    selected = min(first, key=first.get)
    second = at(1)
    return dict(first_m=first, selected=selected, next_m=second,
                gain_m=second["base"]-second[selected])


def guard(saved, obs, actions, panda, deadline):
    from m4_world import World
    from m51_attributes import export_snapshot
    from m51_safety import safe

    # No contact during positioning. Keep the whole contact segment in one
    # scratch rollout so the object is never reset between contact points.
    sweep = dict(actions[-2], points=actions[-2]["points"]+actions[-1]["points"])
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"world"
        export_snapshot(saved, panda, path)
        world = World(path)
        try:
            for packet in [*actions[:-2], sweep]:
                if not safe(world, obs, packet, deadline, light_contact=packet is sweep):
                    raise ValueError(f"unsafe through {packet['points'][-1]['frame']}")
                obs = dict(frame=packet["points"][-1]["frame"],
                           encoder=dict(joint_rad=world.encoders()[1]))
        finally:
            world.close()


def preview(members, obs, actions, panda, deadline=5600, *, scales=None, history_m=None):
    import m51_diagnostics
    import m51_disagreement

    start = time.monotonic()
    row = dict(actions=actions)
    videos = None
    try:
        if (len(actions) < 2 or any(not a.get("points") for a in actions)
                or [a["points"][-1]["frame"] for a in actions[-2:]] != [5200, 5600]
                or actions[-2]["level"] != actions[-1]["level"]):
            raise ValueError("expected matching contact packets ending at 5200 and 5600")
        row["interaction_s"] = 5.6
        if obs["frame"] != 0 or 5600 > deadline:
            raise ValueError("deadline")
        for saved in members.values():
            guard(saved, obs, actions, panda, deadline)
        diag = m51_diagnostics.candidate(members["base"], actions, panda,
                                         scales or {"table_friction": .1})
        forecast, videos = m51_disagreement.candidate(
            members, actions, panda, [5200, 5600], history_m or dict.fromkeys(members, 0.))
        row.update(diagnostics=diag, sensitivity=diag["singular"][0],
                   disagreement=forecast["score"], forecast=forecast)
    except (ValueError, RuntimeError) as exc:
        row["failure"] = str(exc) or type(exc).__name__
    row["wall_s"] = time.monotonic()-start
    return row, videos


def execute(client, actions, result):
    result.update(replies=[], frame=0)
    tops = []
    for packet in actions:
        reply = client.call(**packet)
        result["replies"].append(reply)
        end = packet["points"][-1]["frame"]
        if not reply.get("ok") or reply.get("through") != end:
            raise ValueError(f"rejected: {reply}")
        deadline = time.monotonic()+15
        while result["frame"] < end:
            time.sleep(.02)
            obs = client.call("sense")
            if "frame" not in obs or time.monotonic() > deadline:
                raise RuntimeError("stalled")
            result["frame"] = obs["frame"]
        if end in (5200, 5600):
            if round(obs["top"]["time_s"]*1000) != end:
                raise ValueError("stale exposure")
            tops.append(obs["top"])
    return tops


def search(members, obs, grid, panda, objective, seed=80, **options):
    trials = [preview(members, obs, actions, panda, **options) for actions in grid]
    rows = [r for r, _ in trials]
    result = choose(rows, objective, seed)
    index = result["index"]
    return dict(result, rows=rows), None if index is None else trials[index][1]


def run(client, panda, objective):
    import m32
    import m51_scene
    from m51_disagreement import _image

    start = time.monotonic()
    cap = client.call("capabilities")
    if cap["version"] != "m5.1":
        raise ValueError("expected M5.1")
    obs = client.call("sense")
    base = m51_scene.estimate(obs, panda)
    members = {"base": base, "rough": dict(base, belief=m32.update(
        base["belief"], {"table_friction": .9}))}
    grid = candidates(base["world"], cap["workspace_m"])
    result, videos = search(members, obs, grid, panda, objective)
    try:
        if videos is None:
            raise ValueError("no feasible motion")
        row = result["rows"][result["index"]]
        tops = execute(client, row["actions"], result)
        Path("top.json").write_text(json.dumps(tops))
        observed = np.stack([_image(top, base["world"]) for top in tops])
        np.savez("depth.npz", observed=observed, **videos)
        result.update(evaluate(videos, observed))
    except (ValueError, RuntimeError, EOFError) as exc:
        result["failure"] = str(exc)
    result.update(wall_s=time.monotonic()-start, objective=objective)
    Path("result.json").write_text(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    import sys
    from target_client import TargetClient

    run(TargetClient(sys.stdin, sys.stdout), os.environ["M4_PANDA"], sys.argv[1])
