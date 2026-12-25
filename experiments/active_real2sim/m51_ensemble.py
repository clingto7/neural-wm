"""Sequential development evidence for executable M5.1 worlds. Counts are not probabilities."""
from copy import deepcopy
from math import isfinite
from statistics import mean

from m51_fit import KEY, _change


def initialize(saved, starts=(.8, .5, .35, .2)):
    if len(set(starts)) != len(starts) or len(starts) < 2:
        raise ValueError("need distinct starts")
    return dict(history=[], best=None, members={
        f"w{i}": _change(deepcopy(saved), mu) for i, mu in enumerate(starts)})


def reset(state, identity=None):
    """Return a fresh portable snapshot without changing the learned state."""
    return deepcopy(state["members"][identity if identity is not None else state["best"]])


def advance(state, observation, score, *, tolerance=.002, step=.025):
    """score(snapshot) returns one loss per reset, oldest first, through observation."""
    history = state["history"] + [observation]
    if observation in state["history"] or not (0 <= tolerance < float("inf")
                                                and 0 < step < float("inf")):
        raise ValueError("invalid observation or search settings")

    def evaluate(saved):
        losses = list(map(float, score(deepcopy(saved))))
        if len(losses) != len(history) or not all(isfinite(x) and x >= 0 for x in losses):
            raise ValueError("expected finite losses for current prefix")
        return dict(mu=saved["belief"]["values"][KEY], losses=losses, joint=mean(losses))

    before = {k: evaluate(v) for k, v in state["members"].items()}
    previous = state["best"]
    if previous is not None:
        for name, item in before.items():
            if item["losses"][:-1] != state["audit"][name]["losses"]:
                raise ValueError("historical evidence changed")

    audit, candidates = {}, {}
    for name, saved in state["members"].items():
        start = before[name]
        trials = [start]
        candidates[name] = saved
        winner = start
        for mu in (start["mu"]-step, start["mu"]+step):
            try:
                proposal = _change(saved, mu)
                trial = evaluate(proposal)
            except ValueError as exc:
                trials.append(dict(mu=mu, reject=str(exc)))
                continue
            trials.append(trial)
            if trial["joint"] < winner["joint"]:
                winner, candidates[name] = trial, proposal
        audit[name] = dict(winner, trials=trials,
                           decision="rollback" if winner is start else "update")

    members, seen = {}, set()
    ranking = sorted(audit, key=lambda k: (audit[k]["joint"], k))
    best = ranking[0]
    for name in ranking:
        item = audit[name]
        if item["joint"] > audit[best]["joint"] + tolerance or item["mu"] in seen:
            item["decision"] = "prune"
        else:
            members[name] = deepcopy(candidates[name])
            seen.add(item["mu"])
    result = dict(history=history, best=best, members=members, audit=audit,
                  tolerance=tolerance, step=step, previous=previous)
    if previous is not None:
        old = before[previous]["losses"]
        result.update(prediction=old[-1],
                      forgetting=mean(audit[best]["losses"][:-1])-mean(old[:-1]))
    return result


def export(state, panda, out):
    """Persist the ranked version and independently runnable copies."""
    import json
    from pathlib import Path
    import mujoco
    from m4_world import World
    import m51_attributes

    if state["best"] is None:
        raise ValueError("unranked prior")
    root = Path(out)
    root.mkdir(parents=True)
    for name in ["best", *state["members"]]:
        saved = reset(state, None if name == "best" else name)
        m51_attributes.export_snapshot(saved, panda, root/name)
        world = World(root/name)
        mujoco.mj_step(world.model, world.data)
        world.reset()
        if world.saved != saved or world.data.time != 0:
            raise RuntimeError("snapshot reset failed")
    (root/"state.json").write_text(json.dumps(state, allow_nan=False, indent=2))


def run(radar, short, out):
    """Fixed #72 dev sequence. Freeze each version before reading the next reset."""
    import json
    import os
    from pathlib import Path

    import torch
    import m51_fit as fit
    import m51_fit_capture as capture
    import m51_replay as replay
    import m51_scene
    import m51_visual

    torch.set_num_threads(1)
    ticks = list(range(4200, 5401, 200))
    episodes = []
    cache = {}

    def score(saved):
        losses = []
        for index, (motion, views) in enumerate(episodes):
            key = index, saved["belief"]["values"][KEY]
            if key not in cache:
                poses, _ = replay.native(replay.model(saved, full=True), motion)
                cache[key] = mean(fit._loss(cloud, poses[t], view)
                                  for t, view in zip(ticks, views, strict=True))
            losses.append(cache[key])
        return losses

    for version, directory in enumerate((radar, short), 1):
        data, motion, frames = fit._read(directory)
        if version == 1:
            prior = data["saved"]
            if "intervention" in data or data["actions"] != m51_scene.probe(prior):
                raise ValueError("expected development sweep")
            state = initialize(prior)
            cloud = m51_visual.build(prior["world"], pitch=.012)
        elif (data["saved"] != prior or data.get("intervention") != capture.VERSION
              or data["actions"] != capture.intervention(prior)):
            raise ValueError("expected same-world short reset")
        if len(motion.pose) <= ticks[-1] or not set(ticks).issubset(frames):
            raise ValueError("missing development frames")
        episodes.append((motion, [fit._view(prior["world"], frames[t]) for t in ticks]))
        state = advance(state, fit._video_id(frames), score)
        state["frames"] = ticks
        root = Path(out)/f"v{version}"
        export(state, os.environ["M4_PANDA"], root)
        state = json.loads((root/"state.json").read_text())
        print(root, state["best"], {k: (v["mu"], v["losses"], v["decision"])
                                    for k, v in state["audit"].items()},
              state.get("prediction"), state.get("forgetting"), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("radar")
    parser.add_argument("short")
    parser.add_argument("out")
    args = parser.parse_args()
    run(args.radar, args.short, args.out)
