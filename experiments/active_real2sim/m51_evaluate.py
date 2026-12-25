"""Evaluator-only paired M5.1 dry runs. No method code or feedback channel."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import shapely as sh
from shapely import affinity

import m51_freeze
import m51_heldout as held
import m51_scene
import m51_replay
from m22_sensors import Sensors
from m22_server import PandaDevice
from m5_geometry import Fixture
from m5_tasks import place, plan as station_plan


def _place(shape, pose):
    x, y, angle = pose
    return affinity.translate(affinity.rotate(shape, angle, origin=(0, 0), use_radians=True), x, y)


def errors(predicted, actual, estimate, target, *, yaw_offset=0.):
    """Frame-aligned world xy (m), yaw (rad). Asymmetric upright objects."""
    p, a = np.asarray(predicted), np.asarray(actual)
    if p.shape != a.shape or p.ndim != 2 or p.shape[1] != 3 or not len(p):
        raise ValueError("need matching nonempty trajectories")
    delta = p - a
    distance = np.linalg.norm(delta[:, :2], axis=1)*1000
    angle = abs((delta[-1, 2] - yaw_offset + np.pi) % (2*np.pi) - np.pi)
    left, right = _place(estimate, p[-1]), _place(target, a[-1])
    return dict(final_mm=distance[-1], yaw_deg=np.degrees(angle),
                trajectory_rms_mm=np.sqrt(np.mean(distance**2)),
                silhouette_loss=1-left.intersection(right).area/left.union(right).area)


PIN = "9bbb40d11cf25c2f2f015fd1ea1802009cb6be4db3a34a6a3ee46d1fcd42bf48"
SEEDS = {"dev": 24, "surrogate": 91}


def suite():
    return held.open_suite(held.seal(), PIN)


def observe(split, initial, panda):
    seed = SEEDS[split]
    rig = Fixture(SimpleNamespace(seed=seed, panda=panda, mesh=None, scale=1.,
                                  split="dev" if split == "dev" else "unseen", bullet=False))
    place(rig.data, station_plan(rig, -1)[0] if initial is None else initial)
    mj.mj_forward(rig.model, rig.data)
    device = PandaDevice(rig)
    try:
        sample = Sensors(device, "B", seed, ready_at_reset=True).snapshot()
        return dict(frame=0, top=sample["top"], encoder=sample["encoder"])
    finally:
        device.renderer.close()


def baseline(path, split, panda):
    obs = observe(split, None, panda)
    notes = dict(prior="uniform .25 kg", evidence="reset top RGB-D",
                 uncertainty="unknown friction", validation="unfitted",
                 limitations="extrusion", revision="29ab556")
    return m51_freeze.freeze(path, [m51_scene.estimate(obs, panda)],
                             [dict(request=dict(op="sense"), reply=obs)], notes,
                             panda_path=panda)


def bind(path, pin, split, panda):
    bundle = m51_freeze.load(path, pin)
    reference = observe(split, None, panda)
    if not any(event["request"]["op"] == "sense" and
               all(event["reply"].get(k) == v for k, v in reference.items())
               for event in bundle.history):
        raise ValueError("wrong object or missing canonical reset")
    return bundle


def _shape(saved):
    world = saved["world"]
    return sh.union_all([sh.box(x, y, u, v)
                         for x, y, _, u, v, _ in world.get("display_m", world["boxes_m"])])


def _register(saved, obs, panda):
    if set(obs) != {"frame", "top", "encoder"}:
        raise ValueError("only public reset")
    current = m51_scene.estimate(obs, panda)
    source, target = _shape(saved), _shape(current)
    xy = current["world"]["origin_m"][:2]
    angle = max(np.deg2rad(np.arange(-180, 180, 2)),
                key=lambda a: _place(source, (0, 0, a)).intersection(target).area)
    return [*xy, angle]


def _pose(q):
    x, y, _, w, i, j, k = q
    return [x, y, np.arctan2(2*(w*k+i*j), 1-2*(j*j+k*k))]


def preview(bundle, index, observation, commands):
    world = bundle.world(index)
    try:
        reset = _register(world.saved, observation, bundle.root/"0/panda.xml")
        world.reset(reset, observation["encoder"]["joint_rad"])
        servo = world.system0
        poses = []
        for command in commands:
            try:
                servo.submit(command)
            except ValueError:
                return dict(reset=reset, poses=poses, rejected=True)
            while servo.pending:
                servo.tick(lambda *_: None)
                if servo.frame % 10 == 0:
                    poses.append(_pose(world.data.qpos[7:14]))
        return dict(reset=reset, poses=poses, rejected=False)
    finally:
        world.close()


def seal_predictions(path, rows):
    blob = json.dumps(rows, sort_keys=True, allow_nan=False).encode()
    with path.open("xb") as stream:
        stream.write(blob)
    return hashlib.sha256(blob).hexdigest()


def read_predictions(path, pin):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != pin:
        raise ValueError("prediction changed after seal")
    return json.loads(blob)


def schedule(plan):
    if set(plan) != set(SEEDS) or any(type(pair) not in (tuple, list) or len(pair) != 2
                                      for pair in plan.values()):
        raise ValueError("expected only two frozen (path, digest) pairs")
    cases = suite()["cases"]
    return [(split, case) for split in SEEDS for case in cases]


def replay(saved, reset, initial_joint_rad, motion, panda):
    samples = [dict(frame=0, joint_rad=initial_joint_rad), *motion]
    rows = []
    for i, sample in enumerate(samples):
        if set(sample) != {"frame", "joint_rad"} or sample["frame"] != i*10:
            raise ValueError("need consecutive encoder samples only")
        rows.append(dict(frame=i*10, encoder=dict(time_s=i*.01, joint_rad=sample["joint_rad"])))
    path = m51_replay.motion(rows, panda)
    model = m51_replay.model(saved, full=True)
    x, y, angle = reset
    model.qpos0[:2] = [x, y]
    model.qpos0[3:7] = [np.cos(angle/2), 0, 0, np.sin(angle/2)]
    states, _ = m51_replay.native(model, path)
    return [_pose(q) for q in states[10::10]]


def evaluate(plan, panda, out):
    jobs = schedule(plan)
    bundles = {s: bind(*plan[s], s, panda) for s in SEEDS}
    predictions, observations = [], {}
    for split, case in jobs:
        key = (split, tuple(case["initial"]))
        if key not in observations:
            observations[key] = observe(split, case["initial"], panda)
        obs = observations[key]
        bundle = bundles[split]
        predictions.append(dict(split=split, stratum=case["stratum"], pin=plan[split][1],
                                initial_joint_rad=obs["encoder"]["joint_rad"],
                                commands=case["commands"],
                                members=[preview(bundle, i, obs, case["commands"])
                                         for i in range(len(bundle))]))

    path = out/"predictions.json"
    pin = seal_predictions(path, predictions)
    (out/"seal").write_text(pin)
    # First execution occurs only after every member and case has been sealed.
    runs = held.replay(held.seal(), PIN, panda)
    seal_predictions(out/"execution.json", runs)
    predictions = read_predictions(path, pin)
    bundles = {s: bind(*plan[s], s, panda) for s in SEEDS}
    report, diagnostics = [], []
    for (_, case), prediction, run in zip(jobs, predictions, runs, strict=True):
        split = prediction["split"]
        if (split != run["split"] or prediction["stratum"] != run["stratum"] or
                any(prediction[k] != v for k, v in run["preview"].items())):
            raise ValueError("unpaired execution")
        _, target, _ = held.load_asset(SEEDS[split] + (2**64 if split == "surrogate" else 0))
        actual = [_pose(t["xyz_wxyz"]) for t in run["truth"]]
        for i, member in enumerate(prediction["members"]):
            row = dict(split=split, stratum=run["stratum"], member=i, status=run["status"],
                       direct_frames=len(run["direct_frames"]), last_frame=run["last_frame"],
                       preview_rejected=member["rejected"])
            report.append(row)
            if run["status"] == "failed":
                row["error"] = run["error"]
                continue
            if member["rejected"] or [t["frame"] for t in run["truth"]] != list(
                    range(10, run["last_frame"]+1, 10)):
                raise ValueError("incomplete prediction or truth")
            world = bundles[split].world(i)
            saved = world.saved
            world.close()
            shape = _shape(saved)
            poses = replay(saved, member["reset"], prediction["initial_joint_rad"],
                           run["motion"], panda)
            diagnostics.append(dict(split=split, stratum=row["stratum"], member=i, poses=poses))
            offset = member["reset"][2] - case["initial"][2]
            row["preview"] = errors(member["poses"], actual, shape, target, yaw_offset=offset)
            row["replay"] = errors(poses, actual, shape, target, yaw_offset=offset)
    seal_predictions(out/"replay.json", diagnostics)
    seal_predictions(out/"report.json", dict(suite=PIN, seal=pin, mujoco=mj.__version__,
                     symmetry="C1", visual="final orthographic footprint 1-IoU",
                     proxy="System 0 vs full extrusion prescribed TCP, 10 kg tool",
                     rows=report))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panda", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args(argv)
    args.out.mkdir(mode=0o700)
    if args.plan:
        plan = json.loads(args.plan.read_text())
    else:
        plan = {s: [str(args.out/s), baseline(args.out/s, s, args.panda)] for s in SEEDS}
    seal_predictions(args.out/"plan.json", plan)
    evaluate(plan, args.panda, args.out)


if __name__ == "__main__":
    main()
