"""Private, post-freeze friction interventions on the two public dry-run objects."""
import argparse
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import numpy as np
import mujoco as mj

import m51_evaluate as ev
import m51_ranking as rank
import m51_scene
from geometry import MeshAsset
from m23_trajectory import PandaPlant, Trajectories
from m4_world import World
from m5_control import Servo
from m5_geometry import Fixture
from m51_mpc_policy import plan

FIT = "8421ff16b1f1c7883f36d5c552bfcc54973996c3704f243d6a09967fefef01bd"


def read_fit(path):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != FIT:
        raise ValueError("expected #72 dev24 frozen-v1")
    fit = json.loads(blob)
    return dict(before=fit["initial"], after=fit["saved"]["belief"]["values"]["table_friction"])


def freeze_controls(split, fit):
    controls = dict(default=.5, random=np.random.default_rng(88).uniform(.22, .60))
    if split == "dev":
        controls.update(fit)
    return controls


def diagnose(rows):
    """Triples of relative friction error, trajectory mean and choice regret."""
    est, oracle = rows["estimated"], rows["oracle"]

    def reversals(i, j):
        return [[a, b] for a, x in est.items() for b, y in est.items()
                if x[i] + 1e-12 < y[i] and x[j] > y[j]]

    gain = {a: est["truth"][1]-x[1] for a, x in est.items()
            if x[0] and x[1] < est["truth"][1]}
    return dict(equivalent_gain_mm=gain,
                compensation_candidates=[a for a in gain if oracle[a][1] > oracle["truth"][1]],
                friction_vs_prediction=reversals(0, 1),
                friction_vs_operation=reversals(0, 2),
                prediction_vs_operation=reversals(1, 2))


ENDS = [-.025, .02, .065]
DISTANCE = .10


def commands(saved):
    actions = {c["stratum"]: c["commands"] for c in ev.suite()["cases"]
               if c["stratum"] in ("iid", "direction", "speed", "region", "continuous")}
    w = saved["world"]
    x, y, z = w["origin_m"]
    radius = max(np.hypot(i, j) for b in w["boxes_m"] for i in (b[0], b[3])
                 for j in (b[1], b[4]))
    low = max(.029, z+.03)
    for i, end in enumerate(ENDS):
        actions[f"push{i}"] = [
            dict(op="trajectory", level="L1", points=[
                dict(frame=t, target=[x, float(y+offset), float(h), 0, 1, 0, 0])])
            for t, offset, h in [(1800, -radius-.03, .19), (3600, -radius-.03, low),
                                 (5400, end, low)]]
    return actions


def rollout(rig, servo, actions, asset, offset, reset):
    result = {}
    for name, packets in actions.items():
        reset()
        poses = []
        for packet in packets:
            servo.submit(packet)
            while servo.pending:
                servo.tick(lambda *_: None)
                if servo.frame % 10 == 0:
                    pose = rig.data.qpos[7:14].copy()
                    rotation = np.empty(9)
                    mj.mju_quat2Mat(rotation, pose[3:])
                    pose[:3] += rotation.reshape(3, 3)[:, 2]*offset
                    poses.append(ev._pose(pose))
        if any(w.number for w in rig.data.warning) or not np.isfinite(poses).all():
            raise ValueError(f"unstable {name}")
        result[name] = dict(poses=poses, scores=rank._scores(asset, rig.data.qpos[7:14], offset))
    return result


def preview(folder, saved, panda, actions, controls):
    m51_scene.export(saved, panda, folder)
    world = World(folder, budget_s=6.)
    try:
        boxes = np.asarray(saved["world"]["boxes_m"])
        lo, hi = boxes[:, :3], boxes[:, 3:]
        asset = MeshAsset([], [], np.c_[lo[:, :2]+hi[:, :2], hi[:, :2]-lo[:, :2]]/2, hi[0, 2])
        m = world.model
        table = m.geom("table").id
        mask = (m.pair_geom1 == table) | (m.pair_geom2 == table)
        if mask.sum() != len(boxes):
            raise ValueError("table pairs")
        cache = {}
        for mu in set(controls.values()):
            m.pair_friction[mask, :2] = mu
            cache[mu] = rollout(world, world.system0, actions, asset, asset.height/2, world.reset)
        return {key: cache[mu] for key, mu in controls.items()}
    finally:
        world.close()


def target(rig, actions):
    initial = rig.data.qpos.copy()
    servo = Servo(Trajectories(PandaPlant(rig), 6))

    def reset():
        mj.mj_resetData(rig.model, rig.data)
        rig.data.qpos[:] = initial
        mj.mj_forward(rig.model, rig.data)
        servo.reset()

    return rollout(rig, servo, actions, rig.asset, 0., reset)


def choose(predicted, actual):
    choice = int(np.argmin(predicted))
    errors = []
    for i in range(4):
        for j in range(i):
            if actual[i] != actual[j]:
                delta = (predicted[i]-predicted[j])*(actual[i]-actual[j])
                errors.append(.5 if delta == 0 else float(delta < 0))
    return dict(choice=choice, loss_mm=actual[choice]-min(actual),
                predicted_mm=predicted, actual_mm=actual,
                inversion=np.mean(errors) if errors else None)


def score(pred, actual, shape, rig, origin):
    names = [name for name in actual if not name.startswith("push")]
    errors = {k: ev.errors(pred[k]["poses"], actual[k]["poses"], shape, rig.shape)
              for k in names}
    for k in names:
        xy = np.array(pred[k]["poses"])[:, :2]-np.array(actual[k]["poses"])[:, :2]
        errors[k]["mean_mm"] = 1000*np.linalg.norm(xy, axis=1).mean()

    def endpoints(rows):
        return [1000*np.linalg.norm(np.array(rows[k]["poses"][-1][:2])-rank.GOAL[:2])
                for k in ("iid", "direction", "speed", "region")]

    ranking = {task: rank.metrics(*[[rows[k]["scores"][task] for k in names]
                                    for rows in (pred, actual)])
               for task in ("pose", "region")}
    motion = [pred[f"push{i}"]["poses"][-1][1]-origin[1] for i in range(len(ENDS))]
    decision = plan(dict(commands_m=ENDS, motion_m=motion), [0., 0.],
                    dict(center_m=[0., DISTANCE]), 2)
    choice = ENDS.index(decision["end_m"][1])
    distances = [1000*np.linalg.norm(np.array(actual[f"push{i}"]["poses"][-1][:2])
                                     - [origin[0], origin[1]+DISTANCE]) for i in range(len(ENDS))]
    return dict(errors=errors, four=choose(endpoints(pred), endpoints(actual)),
                mean_mm=np.mean([min(100., e["mean_mm"]) for e in errors.values()]),
                rms_mm=np.mean([v["trajectory_rms_mm"] for v in errors.values()]),
                **ranking, mpc_choice=choice, motion_m=motion, actual_mm=distances,
                mpc_loss_mm=distances[choice]-min(distances))


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def evaluate(out, split, frozen, panda):
    saved, actions = frozen["saved"], frozen["actions"]
    rig = Fixture(SimpleNamespace(seed=ev.SEEDS[split], panda=panda, mesh=None, scale=1.,
                                  split="dev" if split == "dev" else "unseen", bullet=False))
    controls = dict(frozen["controls"], truth=rig.friction)
    for pct in (10, 30):
        controls[f"minus{pct}"] = rig.friction*(1-pct/100)
        controls[f"plus{pct}"] = rig.friction*(1+pct/100)
    oracle = deepcopy(saved)
    oracle["world"]["boxes_m"] = [[x-w, y-h, 0., x+w, y+h, rig.asset.height]
                                   for x, y, w, h in rig.asset.boxes]
    worlds = dict(estimated=saved, oracle=oracle)
    predictions = {g: preview(out/f"{split}-{g}", s, panda, actions, controls)
                   for g, s in worlds.items()}
    write(out/f"{split}-predictions.json", predictions)
    actual = target(rig, actions)
    write(out/f"{split}-actual.json", actual)
    return summarize(worlds, controls, predictions, actual, rig)


def summarize(worlds, controls, predictions, actual, rig):
    group = {}
    triples = {}
    for g, s in worlds.items():
        group[g], triples[g] = {}, {}
        shape = ev._shape(s)
        for key, mu in controls.items():
            row = score(predictions[g][key], actual, shape, rig, s["world"]["origin_m"])
            row.update(mu=mu, error=100*abs(mu-rig.friction)/rig.friction)
            group[g][key] = row
            triples[g][key] = row["error"], row["mean_mm"], row["four"]["loss_mm"]
    group["diagnosis"] = diagnose(triples)
    return group


def main(argv=None):
    parser = argparse.ArgumentParser()
    for name in ("panda", "fit", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args(argv)
    fit = read_fit(args.fit)
    args.out.mkdir()
    frozen = {}
    for split in ev.SEEDS:
        obs = ev.observe(split, [0, 0, 0], args.panda)
        saved = m51_scene.estimate(obs, args.panda)
        frozen[split] = dict(saved=saved, actions=commands(saved), controls=freeze_controls(split, fit))
    write(args.out/"frozen.json", frozen)
    frozen = json.loads((args.out/"frozen.json").read_text())
    objects = {k: evaluate(args.out, k, v, args.panda) for k, v in frozen.items()}
    write(args.out/"report.json", dict(objects=objects, fit=FIT, suite=ev.PIN, mujoco=mj.__version__))


if __name__ == "__main__":
    main()
