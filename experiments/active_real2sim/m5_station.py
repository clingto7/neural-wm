"""Private M5 station. The method receives only the JSONL pipes."""

import argparse
import sys
from pathlib import Path

import numpy as np

import m5_tasks as tasks
from m4_tasks import TaskSession
from m5_clock import stream
from m5_control import Servo
from m21_server import emit
from m22_sensors import Sensors
from m22_server import PandaDevice
from m23_trajectory import PandaPlant, Trajectories
from station import Station

VERSION = "m5.1"


class Session(TaskSession):
    def task_brief(self):
        return tasks.brief(self.task, self.mode)

    def start_xy(self, index, trial):
        self.start, goal, self.half, rejected = tasks.plan(self.rig, index, trial)
        self.goals[index] = goal
        self.event("sample", initial=self.start.tolist(), rejected_bounds=rejected)
        return self.start[:2]

    def extensions(self):
        return dict(super().extensions(), capabilities=self.command)

    def command(self, request, rig, record):
        if request == {"op": "capabilities"}:
            return dict(
                version=VERSION,
                robot="Panda",
                units=["m", "rad", "s"],
                sensors=["encoder", "top", "wrist"],
                **self.servo.capabilities(),
            )
        if request["op"] == "trajectory":
            if self.phase not in ("exploration", "deployment"):
                raise ValueError
            return self.servo.submit(request)
        reply = super().command(request, rig, record)
        if request["op"] == "sense":
            reply["frame"] = self.servo.frame
            if self.phase == "deployment":
                reply["goal"] = self.goal
        elif request["op"] in ("deploy", "end_attempt", "end_exploration"):
            self.servo.reset()
        return reply


def run(args, audit):
    import mujoco as mj

    from m5_geometry import Fixture, projected, score

    rig = Fixture(args)
    m, d = rig.model, rig.data
    device = PandaDevice(rig)
    try:
        plant = PandaPlant(rig)
        if args.bullet:
            from m4_bullet import BulletPlant

            plant = BulletPlant(rig, rig.friction)
        control = Trajectories(plant, args.budget_s)
        sensors = Sensors(device, args.profile, args.seed, ready_at_reset=True)
        station = Station(sensors, control.trajectory)

        def reset(xy, task, goal=None):
            nonlocal contacts
            contacts = 0
            mj.mj_resetData(m, d)
            d.qpos[:7] = rig.rest
            start = life.start if goal is not None else tasks.plan(rig, -1)[0]
            tasks.place(d, start)
            mj.mj_forward(m, d)
            if any(c.dist < -1e-6 for c in d.contact):
                raise RuntimeError("initial penetration")
            if args.bullet:
                plant.reset()
            if goal is not None:
                life.goal = tasks.encode(rig, device, start, goal, life.half, task, args.mode)
                sensors.noise = np.random.default_rng(
                    [rig.seed, life.index, life.counts[life.index], 11]
                )
                sensors.timing = np.random.default_rng(
                    [rig.seed, life.index, life.counts[life.index], 12]
                )
            control.start_s = d.time
            sensors.reset_stream()

        finals = []
        contacts = 0

        def log(row):
            row.update(time_s=d.time, frame=round(d.time / plant.dt))
            if row["event"] == "session":
                row.update(
                    fixture=VERSION,
                    profile=args.profile,
                    budget_s=args.budget_s,
                    asset=rig.source,
                    split=args.split,
                    mode=args.mode,
                    engine="bullet" if args.bullet else "mujoco",
                    mujoco=mj.__version__,
                    table_top=rig.top,
                    table_center=rig.center.tolist(),
                    table_half=rig.half_size.tolist(),
                    mass=rig.mass,
                    friction=rig.friction,
                    color=rig.color.tolist(),
                )
            if row["event"] in ("end_attempt", "end_exploration"):
                row["contact_ticks"] = contacts
                row["object"] = d.qpos[7:].tolist()
            if row["event"] == "end_attempt":
                finals.append((row.copy(), life.goals[life.index], life.half))
            emit(audit, {"lifecycle": row})

        def incident():
            nonlocal contacts
            block = m.body("object").id
            tool = m.body("tool").id
            touching = (
                plant.touching
                if args.bullet
                else any(
                    c.dist <= 0 and set(m.geom_bodyid[c.geom]) == {block, tool} for c in d.contact
                )
            )
            contacts += int(touching)
            for contact in d.contact:
                bodies = set(m.geom_bodyid[contact.geom])
                if (
                    contact.dist < -0.002
                    and tool not in bodies
                    and (block in bodies or m.geom("table").id in contact.geom)
                    and bodies - {0, block}
                ):
                    return "safety"
            # Emergency interlock only. No ordinary command is conditioned on
            # surface or object truth. Tip is a capsule with its axis along z.
            tip = d.geom("tip")
            radius, length = m.geom("tip").size[:2]
            if tip.xpos[2] - abs(tip.xmat[8]) * length - radius < rig.top - 0.0005:
                return "safety"
            if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):
                return "safety"
            if d.qpos[9] < rig.top - 0.04:
                return "drop"
            if not control.fits(1):
                return "timeout"

        life = Session(
            station,
            reset,
            incident,
            log,
            task=args.task,
            seed=args.seed,
            cases=args.cases,
            k=args.k,
        )
        try:
            life.mode, life.rig = args.mode, rig
            reset(None, None)
            life.servo = Servo(control)
            stream(rig, audit, life, sys.stdin, sys.stdout)
        finally:
            life.event("session_end")
        for row, goal, half in finals:
            rot = np.empty(9)
            mj.mju_quat2Mat(rot, np.array(row["object"][3:]))
            actual = projected(rig.asset, rot.reshape(3, 3))
            metric = score(rig.shape, actual, row["object"][:2], goal, args.task, half)
            success = row["reason"] == "stopped" and metric >= life.task_brief()["threshold"]
            emit(
                audit,
                {
                    "evaluation": {
                        "case": row["case"],
                        "trial": row["trial"],
                        "metric": metric,
                        "success": success,
                        "half_width_m": half,
                    }
                },
            )
    finally:
        device.renderer.close()
        if args.bullet and hasattr(plant, "close"):
            plant.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, choices=["m4.1", VERSION])
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--panda", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--budget-s", type=float, default=8.0)
    parser.add_argument("--profile", choices=["ideal", "A", "B", "C"], default="B")
    parser.add_argument("--task", choices=["pose", "region"], default="pose")
    parser.add_argument("--cases", type=int, default=2)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--mode", choices=["numeric", "image"], default="numeric")
    parser.add_argument("--split", choices=["dev", "unseen"], default="dev")
    parser.add_argument("--bullet", action="store_true")
    args = parser.parse_args()
    if args.version == VERSION and (
        not np.isfinite(args.budget_s) or args.budget_s < 0.001 or not 0 <= args.seed < 2**64
    ):
        parser.error("invalid budget or seed")
    with args.audit.open("x") as audit:
        if args.version == "m4.1":
            from m24_life_demo import run as legacy

            args.m4, args.protocol, args.realtime = True, "main", True
            legacy(args, audit)
        else:
            run(args, audit)


if __name__ == "__main__":
    main()
