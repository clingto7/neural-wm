"""Independent decision-value evaluator for frozen M5.1 worlds."""
# Everything below runs in the evaluator. No bundle programs are imported.
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from shapely import affinity

from geometry import MeshAsset
from m22_sensors import Sensors
from m22_server import PandaDevice
import m51_freeze
import m51_heldout
import m51_scene
from m5_geometry import Fixture, projected, score
from m5_tasks import place


def _ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[inverse]


def select(predicted):
    valid = [i for i, x in enumerate(predicted) if x is not None and np.isfinite(x)]
    return max(valid, key=predicted.__getitem__, default=None)


def metrics(predicted, actual):
    choice = select(predicted)
    pairs = [(x, y) for x, y in zip(predicted, actual, strict=True)
             if x is not None and y is not None and np.isfinite([x, y]).all()]
    rho = None
    if pairs:
        x, y = zip(*pairs)
        if len(set(x)) > 1 and len(set(y)) > 1:
            rho = float(np.corrcoef(_ranks(x), _ranks(y))[0, 1])
    best = max((y for y in actual if y is not None and np.isfinite(y)), default=None)
    reward = actual[choice] if choice is not None else None
    if reward is not None and not np.isfinite(reward):
        reward = None
    return dict(choice=choice, best=best, reward=reward, pairs=len(pairs), spearman=rho,
                regret=None if best is None else best - (reward or 0),
                hit=None if best is None else reward == best)


PIN = "9bbb40d11cf25c2f2f015fd1ea1802009cb6be4db3a34a6a3ee46d1fcd42bf48"
GOAL = (.045, .08, .4)
HALF = .115


def _scores(asset, pose, offset=0.):
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, np.asarray(pose[3:]))
    rotation = rotation.reshape(3, 3)
    shape = projected(asset)
    target = affinity.translate(shape, -shape.centroid.x, -shape.centroid.y)
    actual = projected(asset, rotation)
    xy = pose[:2] + rotation[:2, 2] * offset
    return {task: round(score(target, actual, xy, GOAL, task, HALF), 10)
            for task in ("pose", "region")}


def _collect(actions, run):
    result = dict(pose=[], region=[], errors=[])
    for action in actions:
        try:
            values = run(action)
            error = None
        except (ValueError, RuntimeError, mj.FatalError) as exc:
            values = {}
            error = type(exc).__name__ + (f" {exc}" if str(exc) else "")
        for task in ("pose", "region"):
            result[task].append(values.get(task))
        result["errors"].append(error)
    return result


def predict(bundle, actions):
    """Preview evaluator-supplied commands from each frozen frame-zero estimate."""
    predictions = []
    for index in range(len(bundle)):
        world = bundle.world(index, budget_s=6.)
        geometry = world.saved["world"]
        boxes = np.asarray(geometry.get("display_m", geometry["boxes_m"]))
        lo, hi = boxes[:, :3], boxes[:, 3:]
        height = hi[0, 2]
        if not (np.all(lo[:, 2] == 0) and np.all(hi[:, 2] == height)):
            raise ValueError("expected #67 single extrusion")
        asset = MeshAsset([], [], np.c_[lo[:, :2]+hi[:, :2], hi[:, :2]-lo[:, :2]]/2, height)

        def preview(commands):
            world.reset()
            for command in commands:
                world.system0.submit(command)
                while world.system0.pending:
                    world.system0.tick(lambda *_: None)
            return _scores(asset, world.data.qpos[7:14], height/2)

        result = _collect(actions, preview)
        result["choices"] = {task: select(result[task]) for task in ("pose", "region")}
        predictions.append(result)
    return predictions


def compare(predictions, actual):
    """Check locked decisions and score every world against one paired replay."""
    results = []
    for world in predictions:
        result = {task: metrics(world[task], actual[task]) for task in ("pose", "region")}
        if world["choices"] != {task: row["choice"] for task, row in result.items()}:
            raise ValueError("prediction and locked choice disagree")
        results.append(result)
    return results


def _capture(panda, seed, split):
    rig = Fixture(SimpleNamespace(panda=panda, seed=seed, split=split,
                                  mesh=None, scale=1., bullet=False))
    place(rig.data, (0, 0, 0))
    mj.mj_forward(rig.model, rig.data)
    device = PandaDevice(rig)
    try:
        obs = Sensors(device, "B", seed, ready_at_reset=True).snapshot()
        return dict(frame=0, **obs), rig.asset
    finally:
        device.renderer.close()


def evaluate(root, panda):
    blob = m51_heldout.seal()
    suite = m51_heldout.open_suite(blob, PIN)
    actions = {c["stratum"]: c["commands"] for c in suite["cases"]
               if c["initial"] == [0, 0, 0]}
    groups, assets = {}, {}
    for split, seed in (("dev", 24), ("surrogate", 91)):
        obs, assets[split] = _capture(panda, seed, "dev" if split == "dev" else "unseen")
        snapshots = [m51_scene.estimate(obs, panda, mass=m) for m in (.25, .4)]
        notes = dict(revision="m5.1 B #86", prior="uniform 0.25/0.4 kg",
                     evidence="frame 0 top RGB-D and encoder", uncertainty="two masses",
                     validation="initial penetration check", limitations="single extrusion")
        history = [dict(request=dict(op="sense"), reply=obs)]
        pin = m51_freeze.freeze(root/split, snapshots, history, notes, panda_path=panda)
        bundle = m51_freeze.load(root/split, pin)
        groups[split] = dict(pin=pin, actions=list(actions),
                             predictions=predict(bundle, list(actions.values())))

    rows = m51_heldout.replay(blob, PIN, panda)
    for split, group in groups.items():
        by_name = {r["stratum"]: r for r in rows if r["split"] == split}

        def verify(name):
            row = by_name[name]
            if row["status"] == "failed":
                raise RuntimeError(row["error"])
            end = row["truth"][-1]
            if end["frame"] != actions[name][-1]["points"][-1]["frame"]:
                raise AssertionError("unpaired endpoint")
            return _scores(assets[split], end["xyz_wxyz"])

        actual = group["actual"] = _collect(actions, verify)
        group["metrics"] = compare(group["predictions"], actual)
    return dict(suite=PIN, mujoco=mj.__version__, goal=GOAL, half=HALF, splits=groups)


if __name__ == "__main__":
    import sys

    out = Path(sys.argv[1])
    out.mkdir()
    report = evaluate(out, Path(sys.argv[2]))
    with (out/"private.json").open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
