"""Private M2.4 Panda fixture and public JSONL example client."""
import argparse
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from m21_server import emit, serve
from m24_life import Lifecycle
from station import Station


def markings(xml):
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    # Two touching rectangles have exactly the projected T footprint.
    for name, pos, size in (("pose_bar", "0 .195 .0002", ".1 .025 .0001"),
                            ("pose_stem", "0 .095 .0002", ".025 .075 .0001"),
                            ("region", "0 .12 .0002", ".12 .12 .0001")):
        ET.SubElement(world, "geom", name=name, pos=pos, type="box", size=size,
                      rgba=".1 .8 .8 0", contype="0", conaffinity="0")
    return ET.tostring(root, encoding="unicode")


def example():
    binding = dict(weights="none", tools="station-v1", permissions="sensor-motion-v1",
                   world="belief-v1", feedback="closed_loop")
    yield dict(op="sense")
    yield dict(op="end_exploration")
    for policy in ("demo-v1", "demo-v2"):
        yield dict(op="sense")
        yield dict(op="deploy", policy=policy, **binding)
        yield dict(op="trajectory", level="L1", waypoints=[dict(steps=100, target=[0,-.16,.19])])
        yield dict(op="end_attempt", reason="stopped")


def run(args, audit):
    import mujoco as mj
    from m21_panda import PandaRig
    from m22_server import PandaDevice
    from m22_sensors import Sensors
    from m23_trajectory import PandaPlant, Trajectories
    from panda import HOME, ik
    from scene import model
    from vip_push import BLOCK
    from vip_scan import rig as configure

    shape, friction, weight = BLOCK, .3, "bottom"
    if getattr(args, "suite", None):
        from geometry import Solid
        from m4_suite import select
        if not args.m4 or not args.digest or args.entry is None:
            raise ValueError("suite requires M4, digest and entry")
        suite, obj = select(args.suite, args.digest, args.entry, args.task)
        shape, friction, weight = Solid(*obj["shape"]), obj["friction"], obj["ballast"]
        args.seed = obj["seed"]
        args.profile, args.budget_s = suite["profile"], suite["budget_s"]
        args.cases, args.k = suite["cases"], suite["k"]

    bullet = getattr(args, "bullet", False)
    def station_xml(xml):
        xml = markings(configure(xml, args.panda, weight, False))
        if bullet:
            from m4_bullet import without_pairs
            return without_pairs(xml)
        return xml

    class MarkedRig(PandaRig):
        def __init__(self):
            self.model = model(friction, shape=shape, configure=station_xml)
            self.data = mj.MjData(self.model)
            self.rest = ik(self.model, mj.MjData(self.model), HOME, [0., -.16, .19])

    rig = MarkedRig()
    m, d = rig.model, rig.data
    device = PandaDevice(rig)
    try:
        sensors = Sensors(device, args.profile, args.seed, ready_at_reset=True)
        if bullet:
            from m4_bullet import BulletPlant
            plant = BulletPlant(rig, friction)
        else:
            plant = PandaPlant(rig)
        control = Trajectories(plant, args.budget_s)
        endpoint = Station(sensors, control.settled)

        contact_ticks = 0
        contact_onsets = 0
        touching = False

        def reset(xy, task, goal=None):
            nonlocal contact_ticks, contact_onsets, touching
            contact_ticks = contact_onsets = 0
            touching = False
            mj.mj_resetData(m, d)
            d.qpos[:7] = rig.rest
            d.qpos[7:9] = xy
            if goal is not None:
                from m4_tasks import place_markers
                place_markers(m, goal)
            for name in ("pose_bar", "pose_stem", "region"):
                m.geom(name).rgba[3] = float(name.split("_")[0] == task)
            mj.mj_forward(m, d)
            if goal is not None:
                # The same case starts with the same noise independent of prior duration.
                sensors.noise = np.random.default_rng([args.seed, life.index,
                                                       life.counts[life.index], 11])
                sensors.timing = np.random.default_rng([args.seed, life.index,
                                                        life.counts[life.index], 12])
            if bullet:
                plant.reset()
            sensors.reset_stream()
            control.start_s = float(d.time)

        table = m.geom("table").id
        block = m.body("object").id
        tool = m.body("tool").id

        def incident():
            nonlocal contact_ticks, contact_onsets, touching
            current = any(c.dist <= 0 and set(m.geom_bodyid[c.geom]) == {block, tool}
                          for c in d.contact)
            if bullet:
                current = plant.touching
            contact_ticks += int(current)
            contact_onsets += int(current and not touching)
            touching = current
            q = d.qpos[:7]
            if (not np.isfinite(d.qpos).all() or not plant.in_workspace(q)
                    or np.any(q < plant.limits[:, 0]) or np.any(q > plant.limits[:, 1])):
                return "safety"
            for contact in d.contact:
                a, b = contact.geom
                bodies = {m.geom_bodyid[a], m.geom_bodyid[b]}
                # Arm links penetrating the table or object; tip pushing is allowed.
                if (contact.dist < -.002 and tool not in bodies
                        and (block in bodies or table in (a, b))
                        and any(body not in (0, block) for body in bodies)):
                    return "safety"
            if d.body("object").xpos[2] < -.04:
                return "drop"
            if not control.fits(1):
                return "timeout"

        reset([0, 0], args.task if args.protocol == "auxiliary" else None)
        def lifecycle_event(row):
            row.update(time_s=float(d.time), frame=round(d.time / plant.dt))
            if row["event"] in ("end_attempt", "end_exploration", "trajectory_end"):
                row.update(tool_object_contact_s=contact_ticks * plant.dt,
                           tool_object_contact_onsets=contact_onsets)
                row["object_xyz_m"] = d.qpos[7:10].tolist()
                row["object_quat_wxyz"] = d.qpos[10:14].tolist()
            if row["event"] == "session":
                if bullet:
                    row.update(contact_engine="pybullet")
                row.update(profile=args.profile, budget_s=args.budget_s)
                if getattr(args, "suite", None):
                    row.update(suite_sha256=args.digest, entry=args.entry, asset=obj)
            emit(audit, dict(lifecycle=row))

        if getattr(args, "m4", False):
            from m4_tasks import TaskSession
            if args.protocol != "main":
                raise ValueError("M4 requires main protocol")
            life = TaskSession(endpoint, reset, incident, lifecycle_event, task=args.task,
                               seed=args.seed, cases=args.cases, k=args.k)
        else:
            life = Lifecycle(endpoint, reset, incident, lifecycle_event,
                             task=args.task, protocol=args.protocol, seed=args.seed)
        try:
            if getattr(args, "realtime", False):
                from m4_clock import serve_realtime
                serve_realtime(rig, sys.stdin, sys.stdout, audit, life, control)
            else:
                serve(rig, sys.stdin, sys.stdout, audit, extensions=life.extensions())
        finally:
            if life.phase == "deployment":
                life.event("end_attempt", reason="stream_closed")
            elif life.phase == "exploration":
                life.event("end_exploration", reason="stream_closed")
            life.event("session_end")
    finally:
        if bullet and "plant" in locals():
            plant.close()
        device.renderer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("example")
    server = subs.add_parser("serve")
    server.add_argument("--realtime", action="store_true")
    server.add_argument("--bullet", action="store_true")
    server.add_argument("--m4", action="store_true")
    server.add_argument("--suite", type=Path)
    server.add_argument("--digest")
    server.add_argument("--entry", type=int)
    server.add_argument("--cases", type=int, default=2)
    server.add_argument("--k", type=int, default=2)
    server.add_argument("--audit", type=Path, required=True)
    server.add_argument("--panda", type=Path, required=True)
    server.add_argument("--task", choices=("pose", "region"), default="pose")
    server.add_argument("--protocol", choices=("main", "auxiliary"), default="main")
    server.add_argument("--profile", choices=("ideal", "A", "B", "C"), default="B")
    server.add_argument("--seed", type=int, default=24)
    server.add_argument("--budget-s", type=float, default=8.)
    args = parser.parse_args()
    if args.command == "example":
        for request in example():
            print(json.dumps(request))
    else:
        with args.audit.open("x") as audit:
            run(args, audit)


if __name__ == "__main__":
    main()
