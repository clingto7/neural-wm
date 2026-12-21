import tempfile
from pathlib import Path
import unittest
import numpy as np
from arm_task import ArmEstimate
from panda import configure
from protocol import Motion, STEPS


class PandaTest(unittest.TestCase):
    def test_bad_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"panda.xml"
            p.write_text("<mujoco/>")
            with self.assertRaises(ValueError):
                configure("<mujoco/>",p)

    def test_replay_isolation(self):
        sim = object.__new__(ArmEstimate)
        sim.joints = None
        sim.rollout = lambda u,theta,joints: joints
        xy = np.zeros((STEPS+1,2))
        motion = Motion(np.arange(STEPS+1),xy[1:],xy,xy)
        with self.assertRaises(ValueError):
            sim.replay(motion,None)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"arm.npz"
            q = np.ones((STEPS+1,14))
            np.savez(p,joints=q,tcp=xy)
            sim.with_telemetry(p,motion)
            np.testing.assert_array_equal(sim.replay(motion,None)[1],q)
            self.assertIsNone(sim.forecast(motion.command,None))
            self.assertIsNone(sim.at_pose(None,tool=(0,0)).joints)
            np.savez(p,joints=q[:-1],tcp=xy)
            with self.assertRaises(ValueError):
                sim.with_telemetry(p,motion)
