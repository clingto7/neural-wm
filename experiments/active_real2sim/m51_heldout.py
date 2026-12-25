"""Evaluator-only M5.1 dry run. No formal test assets or method callbacks."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from m22_sensors import Sensors
from m22_server import PandaDevice
from m23_trajectory import PandaPlant, Trajectories
from m5_control import Servo
from m5_geometry import Fixture, load_asset
from m5_tasks import place


def check_split(dev, surrogate):
    """Each inventory contains (stable identity, mesh SHA-256) pairs."""
    for inventory in (dev, surrogate):
        if not inventory or any(not name or not re.fullmatch("[0-9a-f]{64}", digest)
                                for name, digest in inventory):
            raise ValueError("missing identity or geometry digest")
    for column in (0, 1):
        if {row[column] for row in dev} & {row[column] for row in surrogate}:
            raise ValueError("object or geometry crosses splits")


def _identity(seed):
    asset, _, source = load_asset(seed)
    geometry = np.append(asset.boxes, asset.height).astype("<f8").tobytes()
    return f"{source['generator']}/{seed}", hashlib.sha256(geometry).hexdigest()


def seal():
    dev = _identity(24)
    surrogate = _identity(2**64 + 91)
    check_split([dev], [surrogate])
    cases = []

    def add(label, x=0, dx=0, duration=1300, start=(0, 0, 0), z=.032, extra=()):
        ends = [(1500, x, -.16), (1500 + duration, x + dx, .005), *extra]
        commands = [
            dict(op="trajectory", level="L1",
                 points=[dict(frame=t, target=[u, v, z, 0, 1, 0, 0])])
            for t, u, v in ends
        ]
        cases.append(dict(stratum=label, initial=start, commands=commands))

    add("iid")
    add("direction", dx=.045)
    add("speed", duration=1800)
    add("region", x=.025)
    add("initial", start=(-.01, .012, .4))
    add("continuous", extra=[(3800, .035, .10)])
    add("miss", z=.15)
    add("rejection", duration=1)
    return json.dumps(dict(version="m5.1-dry-2", profile="B", dev=dev, surrogate=surrogate,
                           cases=cases), sort_keys=True).encode()


def open_suite(blob, pin):
    if hashlib.sha256(blob).hexdigest() != pin or blob != seal():
        raise ValueError("expected pinned development fixture")
    return json.loads(blob)


def _run(row, case, panda):
    surrogate = row["split"] == "surrogate"
    rig = Fixture(SimpleNamespace(panda=panda, seed=91 if surrogate else 24,
                                  split="unseen" if surrogate else "dev",
                                  mesh=None, scale=1., bullet=False))
    m, d = rig.model, rig.data
    place(d, case["initial"])
    mj.mj_forward(m, d)
    if any(c.dist < -1e-6 for c in d.contact):
        raise RuntimeError("initial penetration")
    device = PandaDevice(rig)
    try:
        sensors = Sensors(device, "B", 91 if surrogate else 24, ready_at_reset=True)
        _execute(row, case, rig, sensors)
    finally:
        device.renderer.close()


def _execute(row, case, rig, sensors):
    m, d = rig.model, rig.data
    servo = Servo(Trajectories(PandaPlant(rig), 6))
    tip = m.geom("tip").id
    body = m.body("object").id
    initial = sensors.snapshot()["encoder"]["joint_rad"]
    row["preview"] = dict(initial_joint_rad=initial, commands=case["commands"])
    for command in case["commands"]:
        servo.submit(command)
        while servo.pending:
            servo.tick(lambda *_: None)
            frame = servo.frame
            row["last_frame"] = frame
            if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
                raise RuntimeError("invalid simulation")
            if any(c.dist <= 0 and tip in c.geom and body in m.geom_bodyid[c.geom]
                   for c in d.contact):
                row["direct_frames"].append(frame)
            if frame % 10 == 0:
                measured = sensors.snapshot()["encoder"]
                row["motion"].append(dict(frame=round(measured["time_s"] * 1000),
                                          joint_rad=measured["joint_rad"]))
                row["truth"].append(dict(frame=frame, xyz_wxyz=d.qpos[7:14].tolist()))
    row["status"] = "contact" if row["direct_frames"] else "no_contact"


def replay(blob, pin, panda):
    suite = open_suite(blob, pin)
    rows = []
    for split in ("dev", "surrogate"):
        for case in suite["cases"]:
            row = dict(stratum=case["stratum"], split=split, status="failed",
                       last_frame=0, direct_frames=[], motion=[], truth=[])
            rows.append(row)
            try:
                _run(row, case, panda)
            except (ValueError, RuntimeError, mj.FatalError) as exc:
                row["error"] = type(exc).__name__ + " " + str(exc)
    return rows


def _write(path, value):
    with path.open("x") as out:
        json.dump(value, out, allow_nan=False, sort_keys=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True, dest="mode")
    modes.add_parser("seal").add_argument("path", type=Path)
    run = modes.add_parser("replay")
    run.add_argument("path", type=Path)
    run.add_argument("pin")
    run.add_argument("panda", type=Path)
    run.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "seal":
        blob = seal()
        with args.path.open("xb") as out:
            out.write(blob)
        print(hashlib.sha256(blob).hexdigest())
        return
    blob = args.path.read_bytes()
    open_suite(blob, args.pin)
    args.out.mkdir(mode=0o700)
    for name in ("preview", "motion"):
        (args.out / name).mkdir()
    rows = replay(blob, args.pin, args.panda)
    for index, row in enumerate(rows):
        for name in ("preview", "motion"):
            if name in row:
                _write(args.out / name / f"{index:02}.json", row[name])
    counts = {key: sum(r["status"] == key for r in rows)
              for key in ("contact", "no_contact", "failed")}
    _write(args.out / "private.json", dict(pin=args.pin, mujoco=mj.__version__,
                                           counts=counts, rows=rows))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
