"""Development evaluator. Never pass private fixture data to the method."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import m51_fusion as fusion
import m51_scene
from m51_views import capture
from target_client import TargetClient


def sweep(row):
    for i in range(1, 13):
        q = row["encoder"]["joint_rad"].copy()
        q[0] += 0.018 * i
        yield 100 * i + 10, q


def collect(root, args):
    root.mkdir()
    cmd = [
        sys.executable,
        "-B",
        str(Path(__file__).with_name("m5_station.py").resolve()),
        "--version",
        "m5.1",
        "--profile",
        "B",
        "--panda",
        args.panda,
        "--seed",
        str(args.seed),
        "--split",
        "dev",
        "--audit",
        str(root / "station.audit"),
    ]
    if args.mesh:
        cmd.extend(["--mesh", str(args.mesh), "--scale", str(args.scale)])
    with subprocess.Popen(cmd, cwd=root, stdin=-1, stdout=-1, text=True) as proc:
        try:
            log = capture(TargetClient(proc.stdout, proc.stdin), sweep)
        finally:
            proc.stdin.close()
            proc.stdout.read()
            if proc.wait():
                raise RuntimeError("station failed")
    (root / "observations.json").write_text(json.dumps(log))
    if log["failure"] or any(not a["reply"]["ok"] for a in log["actions"]):
        raise RuntimeError("incomplete sweep")


def main(mode, directory):
    for name in ("notched", "scan"):
        root = Path(directory).resolve() / name
        args = SimpleNamespace(
            seed=24,
            split="dev",
            panda=Path(os.environ["M4_PANDA"]),
            mesh=Path(os.environ["M5_MESH"]) if name == "scan" else None,
            scale=0.7,
            bullet=False,
        )
        if mode == "collect":
            collect(root, args)
        elif mode == "score":
            evaluate(root, args)
        else:
            raise ValueError(mode)


def metrics(w, truth, height, target, predicted):
    from shapely import affinity

    result = dict(
        first_frame=predicted,
        contact_bias_ms=None if None in (target, predicted) else predicted - target,
        height_bias_mm=1000 * (w["boxes_m"][0][5] - height),
    )
    for label, key in (("display", "display_m"), ("collision", "boxes_m")):
        shape = affinity.translate(fusion.footprint(w[key]), *w["origin_m"][:2])
        result[label + "_iou"] = (
            shape.intersection(truth).area / shape.union(truth).area
        )
        result[label + "_hausdorff_mm"] = 1000 * shape.boundary.hausdorff_distance(
            truth.boundary
        )
    return result


def first_contact(rig, servo, body, actions):
    m, d = rig.model, rig.data
    partners = {m.body(body).id, m.body("tool").id}
    for action in actions:
        servo.submit(action)
        while servo.pending:
            servo.tick(lambda *_: None)
            if any(
                c.dist <= 0 and set(m.geom_bodyid[c.geom]) == partners
                for c in d.contact
            ):
                return servo.frame
    return None


def evaluate(root, args):
    import mujoco as mj
    from shapely import affinity
    from m4_world import World
    from m5_control import Servo
    from m23_trajectory import PandaPlant, Trajectories
    from m5_geometry import Fixture
    import m5_tasks

    log = json.loads((root / "observations.json").read_text())
    result = fusion.fuse(log["rows"])
    actions = m51_scene.probe(result["initial"])
    out = root / "frozen"
    out.mkdir()
    (out / "fusion.json").write_text(json.dumps(result, allow_nan=False))
    (out / "actions.json").write_text(json.dumps(actions))
    for name in ("single", "multi"):
        enabled = name == "multi"
        fusion.export(fusion.select(result, enabled, enabled), args.panda, out / name)

    # Private paired reset and direct contact labels only after both exports.
    actions = json.loads((out / "actions.json").read_text())
    rig = Fixture(args)
    x, y, yaw = m5_tasks.plan(rig, -1)[0]
    m5_tasks.place(rig.data, (x, y, yaw))
    mj.mj_forward(rig.model, rig.data)
    truth = affinity.translate(
        affinity.rotate(rig.shape, yaw, (0, 0), use_radians=True), x, y
    )
    target = first_contact(
        rig, Servo(Trajectories(PandaPlant(rig), 8.0)), "object", actions
    )
    report = {key: result[key] for key in ("total", "top_known", "combined_known")}
    report.update(
        target_frame=target, source=rig.source, interaction_s=log["interaction_s"]
    )
    for name in ("single", "multi"):
        world = World(out / name)
        predicted = first_contact(world, world.system0, "estimate", actions)
        report[name] = metrics(
            world.saved["world"], truth, rig.asset.height, target, predicted
        )
    (out / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(root.name, report)


if __name__ == "__main__":
    main(*sys.argv[1:])
