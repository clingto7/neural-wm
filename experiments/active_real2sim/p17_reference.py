"""Private evaluator only: exact replay of registered dev commands, no method imports."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from m23_trajectory import PandaPlant, Trajectories
from m5_control import Servo
from m5_geometry import Fixture
from m5_tasks import plan, place
from m51_heldout import seal


def fixture():
    rig = Fixture(SimpleNamespace(seed=24, mesh=None, scale=1, split="dev", bullet=False,
                                  panda=Path(os.environ["M4_PANDA"])))
    m, d = rig.model, rig.data
    initial = plan(rig, -1)[0]
    mj.mj_resetData(m, d)
    d.qpos[:7] = rig.rest
    place(d, initial)
    mj.mj_forward(m, d)
    return rig, initial


def protocol(offset):
    commands = next(c["commands"] for c in json.loads(seal())["cases"] if c["stratum"] == "continuous")
    for cmd in commands[1:]:
        cmd["points"][0]["target"][0] += offset
    return commands


def state(rig):
    d = rig.data
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, d.qpos[10:14])
    r = rot.reshape(3,3)
    offset = r @ [0., 0., -rig.asset.height/2]
    shift = np.cross(r @ d.qvel[10:13], offset)
    return dict(xyz_wxyz=np.r_[d.qpos[7:10]+offset, d.qpos[10:14]].tolist(),
                twist=np.r_[d.qvel[7:10]+shift, d.qvel[10:13]].tolist(),
                joints=d.qpos[:7].tolist(), joint_velocity=d.qvel[:7].tolist())


def replay(commands):
    rig, initial = fixture()
    servo = Servo(Trajectories(PandaPlant(rig), 8))
    starts = {}
    actual = [rig.data.qpos[7:9].tolist()]
    for cmd in commands:
        starts[servo.frame] = state(rig)
        servo.submit(cmd)
        while servo.pending:
            servo.tick(lambda *_: None)
            actual.append(rig.data.qpos[7:9].tolist())
    if len(actual) != 3801 or any(w.number for w in rig.data.warning):
        raise ValueError("invalid private replay")
    return starts, actual


def training():
    rig, initial = fixture()
    m = rig.model
    c, h = rig.center, rig.half_size
    body = m.body("object")
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, body.iquat)
    rot = mat.reshape(3,3)
    tensor = rot @ np.diag(body.inertia) @ rot.T
    boxes = [[x-w,y-b,0,x+w,y+b,rig.asset.height] for x,y,w,b in rig.asset.boxes]
    starts, _ = replay(protocol(0))
    return dict(boxes=boxes, table=rig.top, bounds=[c[0]-h[0],c[0]+h[0],c[1]-h[1],c[1]+h[1]],
                mass=float(body.mass[0]), com=(body.ipos+[0,0,rig.asset.height/2]).tolist(),
                inertia=tensor.tolist(), friction=rig.friction, yaw=initial[2], starts=starts)


if __name__ == "__main__":
    with open(sys.argv[1], "x") as f:
        json.dump(training(), f, allow_nan=False)
