"""History-only material proposals followed by a fixed public development check."""
import json
import os
from pathlib import Path
from statistics import mean

LIMIT = .002
WINDOW = 3


def trigger(errors):
    return any(min(errors[i:i+WINDOW]) > LIMIT for i in range(len(errors)-WINDOW+1))


def decide(old, trial, cost):
    history, development = old
    past, new = trial
    if not past + cost < history:
        return "history"
    return "accept" if new + cost < development else "development"


TICKS = list(range(4200, 5401, 200))


def _episode(directory, prior=None):
    import m51_fit as fit
    import m51_fit_capture as capture
    import m51_replay as replay
    import m51_scene
    import m51_visual

    data, motion, frames = fit._read(directory)
    saved = data["saved"]
    if prior is None:
        if "intervention" in data or data["actions"] != m51_scene.probe(saved):
            raise ValueError("expected public development sweep")
    elif (saved != prior or data.get("intervention") != capture.VERSION
          or data["actions"] != capture.intervention(prior)):
        raise ValueError("expected same-world development reset")
    if len(motion.pose) <= TICKS[-1] or not set(TICKS).issubset(frames):
        raise ValueError("missing development frames")
    cloud = m51_visual.build(saved["world"], pitch=.012)
    views = [fit._view(saved["world"], frames[t]) for t in TICKS]

    def residuals(snapshot):
        poses, _ = replay.native(replay.model(snapshot, full=True), motion)
        return [fit._loss(cloud, poses[t], view)
                for t, view in zip(TICKS, views, strict=True)]

    return saved, fit._video_id(frames), residuals


def _freeze(radar):
    import m51_ensemble as ensemble

    prior, video, residuals = _episode(radar)
    state = ensemble.advance(ensemble.initialize(prior), video,
                             lambda saved: [mean(residuals(saved))])
    old = ensemble.reset(state)
    errors = residuals(old)
    versions = {"uniform": dict(saved=old, history=errors, extra_dof=0,
                                parent=state["best"])}
    boxes = old["world"]["boxes_m"]
    zone = [str(i) for i, b in enumerate(boxes) if b[0]+b[3] > 0]
    challenger = None
    if trigger(errors):
        if not 0 < len(zone) < len(boxes):
            raise ValueError("empty material region")
        mu = old["belief"]["values"][ensemble.KEY]
        for name, factor in (("low", .5), ("high", 1.5)):
            local = dict.fromkeys(zone, mu*factor)
            saved = dict(old, attributes=dict(table_mu=local))
            versions[name] = dict(saved=saved, history=residuals(saved),
                                  extra_dof=1, parent="uniform")
        challenger = min(("low", "high"), key=lambda k: mean(versions[k]["history"]))
    return dict(source=state, prior=prior, frames=TICKS, versions=versions,
                challenger=challenger, cost=.00001, rule="strict_gain_after_cost_on_both",
                trigger=dict(consecutive=WINDOW, mse_above=LIMIT, fired=trigger(errors)))


def _write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def run(radar, short, out):
    import torch

    torch.set_num_threads(1)
    root = Path(out)
    root.mkdir()
    path = root/"plan.json"
    _write(path, _freeze(radar))
    plan = json.loads(path.read_text())
    if plan["challenger"]:
        _, video, residuals = _episode(short, plan["prior"])
        if video in plan["source"]["history"]:
            raise ValueError("repeated development video")
    else:
        video = None

    import m51_attributes

    versions = plan["versions"]
    challenger = plan["challenger"]
    development = {}
    means = {}
    reason = "no_trigger"
    selected = "uniform"
    if challenger:
        for name, item in versions.items():
            development[name] = residuals(item["saved"])
            means[name] = [mean(item["history"]), mean(development[name])]
        reason = decide(means["uniform"], means[challenger], plan["cost"])
        if reason == "accept":
            selected = challenger

    rejected = {name: (reason if name == challenger else "history_rank")
                for name in versions if name not in ("uniform", selected)}
    for name, item in {**versions, "selected": versions[selected]}.items():
        m51_attributes.export_snapshot(item["saved"], os.environ["M4_PANDA"], root/name)
    result = dict(development_video=video, development=development, means=means,
                  selected=selected, reason=reason, rejected=rejected,
                  rollback=bool(challenger and selected == "uniform"))
    _write(root/"result.json", result)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("radar")
    parser.add_argument("short")
    parser.add_argument("out")
    args = parser.parse_args()
    print(json.dumps(run(args.radar, args.short, args.out)))
