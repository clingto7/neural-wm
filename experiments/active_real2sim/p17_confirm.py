"""Private post-score cross-check against station tick logs; never imported by learner."""
import json
from pathlib import Path
import sys
import numpy as np
from m23_trajectory import PandaPlant, Trajectories
from m5_control import Servo
from p17_reference import fixture


def verify(root):
    root = Path(root)
    results = json.loads((root/"results.json").read_text())
    for i, commands in enumerate(json.loads((root/"actions.json").read_text())):
        rig, _ = fixture()
        servo = Servo(Trajectories(PandaPlant(rig), 8))
        records = []
        with (root/f"confirm{i}"/"private.audit").open() as f:
            for line in f:
                if '"event":"tick"' in line:
                    records.append(json.loads(line)["lifecycle"])
        np.testing.assert_array_equal([r["frame"] for r in records], np.arange(1,3801))
        joints = []
        xy = [rig.data.qpos[7:9].copy()]
        for cmd in commands:
            servo.submit(cmd)
            while servo.pending:
                servo.tick(lambda *_: None)
                joints.append(rig.data.qpos[:7].copy())
                xy.append(rig.data.qpos[7:9].copy())
        np.testing.assert_allclose(joints, [r["joint_rad"] for r in records], atol=1e-10, rtol=0)
        np.testing.assert_array_equal(xy, results["target"][i])
        print(i, "matched", len(records), "ticks")


if __name__ == "__main__":
    verify(sys.argv[1])
