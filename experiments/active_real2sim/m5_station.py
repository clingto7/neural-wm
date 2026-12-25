"""Private M5 station. The method receives only the JSONL pipes."""
import argparse
import sys
from pathlib import Path

from m21_server import emit
from m5_control import Servo
from m5_clock import stream
from m22_server import PandaDevice
from m22_sensors import Sensors
from m23_trajectory import PandaPlant, Trajectories
from m4_tasks import TaskSession
from station import Station

VERSION = "m5.1"


class Session(TaskSession):
    def extensions(self):
        return dict(super().extensions(), capabilities=self.command)

    def command(self, request, rig, record):
        if request == {"op": "capabilities"}:
            return dict(version=VERSION, robot="Panda", units=["m", "rad", "s"],
                        sensors=["encoder", "top", "wrist"], **self.servo.capabilities())
        if request["op"] == "trajectory":
            if self.phase not in ("exploration", "deployment"):
                raise ValueError
            return self.servo.submit(request)
        reply = super().command(request, rig, record)
        if request["op"] == "sense":
            reply["frame"] = self.servo.frame
        elif request["op"] in ("deploy", "end_attempt", "end_exploration"):
            self.servo.reset()
        return reply


def run(args, audit):
    import mujoco as mj
    from m21_panda import PandaRig
    rig = PandaRig(args.panda)
    m, d = rig.model, rig.data
    device = PandaDevice(rig)
    try:
        plant = PandaPlant(rig)
        control = Trajectories(plant, args.budget_s)
        sensors = Sensors(device, args.profile, args.seed, ready_at_reset=True)
        station = Station(sensors, control.trajectory)

        def reset(xy, task, goal=None):
            mj.mj_resetData(m, d)
            d.qpos[:7] = rig.rest
            d.qpos[7:9] = xy
            mj.mj_forward(m, d)
            control.start_s = d.time
            sensors.reset_stream()

        def log(row):
            row.update(time_s=d.time, frame=round(d.time/plant.dt))
            if row["event"] == "session":
                row.update(fixture=VERSION, profile=args.profile, budget_s=args.budget_s)
            emit(audit, dict(lifecycle=row))

        def incident():
            if not control.fits(1):
                return "timeout"

        life = Session(station, reset, incident, log, task=args.task, seed=args.seed,
                       cases=args.cases, k=args.k)
        try:
            life.servo = Servo(control)
            stream(rig, audit, life, sys.stdin, sys.stdout)
        finally:
            life.event("session_end")
    finally:
        device.renderer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, choices=["m4.1", VERSION])
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--panda", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--budget-s", type=float, default=8.)
    parser.add_argument("--profile", choices=["ideal", "A", "B", "C"], default="B")
    parser.add_argument("--task", choices=["pose", "region"], default="pose")
    parser.add_argument("--cases", type=int, default=2)
    parser.add_argument("--k", type=int, default=2)
    args = parser.parse_args()
    with args.audit.open("x") as audit:
        if args.version == "m4.1":
            from m24_life_demo import run as legacy
            args.m4, args.protocol, args.realtime = True, "main", True
            legacy(args, audit)
        else:
            run(args, audit)


if __name__ == "__main__":
    main()
