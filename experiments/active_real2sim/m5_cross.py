"""Private paired contact diagnostic. The scripted calibration motion is evaluator-only."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from m4_bullet import BulletPlant
from m5_control import Servo
from m5_geometry import Fixture, projected, score
from m5_tasks import plan
from m23_trajectory import PandaPlant, Trajectories


def run(args, bullet):
    rig = Fixture(SimpleNamespace(**vars(args), bullet=bullet))
    m, d = rig.model, rig.data
    plant = BulletPlant(rig, rig.friction) if bullet else PandaPlant(rig)
    if bullet:
        plant.reset()
    try:
        servo = Servo(Trajectories(plant, 6))
        # Fixed test input only. Same centered object, reset and controller on both solvers.
        samples = []
        contacts = 0
        commands = []
        for tick, y, z in [(1500, -0.16, 0.032), (2800, 0.005, 0.032), (3800, 0.10, 0.032)]:
            req = {
                "op": "trajectory",
                "level": "L1",
                "points": [{"frame": tick, "target": [0, y, z, 0, 1, 0, 0]}],
            }
            commands.append(req)
            servo.submit(req)
            while servo.pending:
                servo.tick(lambda *_: None)
                if servo.frame % 10 == 0:
                    samples.append(d.qpos[7:14].tolist())
                if bullet:
                    touching = plant.touching
                else:
                    touching = any(c.dist <= 0 and m.geom("tip").id in c.geom for c in d.contact)
                contacts += int(touching)
        if not contacts or not np.isfinite(samples).all() or any(w.number for w in d.warning):
            raise RuntimeError("no valid contact replay")
        _, goal, half, _ = plan(rig, 0)
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, d.qpos[10:14])
        actual = projected(rig.asset, rot.reshape(3, 3))
        return {
            "engine": "bullet" if bullet else "mujoco",
            "source": rig.source,
            "versions": {
                "mujoco": mj.__version__,
                "bullet_api": plant.p.getAPIVersion() if bullet else None,
            },
            "mass_kg": rig.mass,
            "inertia": m.body("object").inertia.tolist(),
            "friction": rig.friction,
            "tool_friction": 0.35,
            "boxes": rig.asset.boxes.tolist(),
            "height": rig.asset.height,
            "commands": commands,
            "contact_ticks": contacts,
            "poses_100hz": samples,
            "goal": goal,
            "half": half,
            "metrics": {
                task: score(rig.shape, actual, d.qpos[7:9], goal, task, half)
                for task in ("pose", "region")
            },
        }
    finally:
        if bullet:
            plant.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda", type=Path, required=True)
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--split", default="dev", choices=["dev", "unseen"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    a, b = [run(args, flag) for flag in (False, True)]
    delta = np.asarray(a["poses_100hz"])[:, :3] - np.asarray(b["poses_100hz"])[:, :3]
    summary = {
        "contact_ticks": [a["contact_ticks"], b["contact_ticks"]],
        "rms_m": float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
        "final_m": float(np.linalg.norm(delta[-1])),
        "scores": [a["metrics"], b["metrics"]],
    }
    with args.out.open("x") as f:
        json.dump(
            {"seed": args.seed, "split": args.split, "runs": [a, b], "summary": summary},
            f,
            allow_nan=False,
        )
    print(summary)
