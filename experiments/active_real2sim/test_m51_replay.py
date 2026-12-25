import os
import unittest

import numpy as np

import m51_replay as replay
from panda import HOME


class ReplayTest(unittest.TestCase):
    def test_joint_only_epoch(self):
        def row(frame, t, angle):
            q = HOME.copy()
            q[0] = angle
            return dict(frame=frame, encoder=dict(time_s=3+t, joint_rad=q.tolist()))

        rows = [row(0, 0, 0), row(12, 0, 0), row(24, .02, .02)]
        path = replay.motion(rows, os.environ["M4_PANDA"])
        self.assertEqual(path.gaps, [(0, 20)])
        self.assertEqual(path.pose.shape, (21, 7))
        np.testing.assert_allclose(path.velocity[:, :3], np.tile(
            (path.pose[-1, :3]-path.pose[0, :3])/.02, (20, 1)), atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(path.pose[:, 3:], axis=1), 1)
        np.testing.assert_allclose(np.linalg.norm(path.velocity[:, 3:], axis=1), 1)
        self.assertAlmostEqual(path.pose[0, 1], 0, places=6)
        with self.assertRaises(ValueError):
            replay.motion(rows, os.environ["M4_PANDA"], max_gap_ms=15)

    @unittest.skipUnless(os.getenv("REPLAY_CAPTURE"), "live station")
    def test_public_capture(self):
        import m51_replay_check as check
        from pathlib import Path
        import json
        root = Path(os.environ["REPLAY_CAPTURE"])
        result = check.capture(root, keep_video=True)
        video = json.loads((root/"top.json").read_text())
        self.assertEqual(video[0]["top"]["time_s"], 0)
        self.assertIn("depth_m", video[-1]["top"])
        self.assertIn("rgb", video[-1]["top"])
        self.assertGreater(len(video), 1)
        self.assertEqual(result["rows"][-1]["frame"], 5400)
        self.assertLess(result["fk_max_abs"], 1e-9)

    def test_switch_and_gradient(self):
        import m32
        world = dict(version="m31-rgbd-2", origin_m=[0, 0, 0],
                     table=dict(schema="m51-table-1", top_m=0, support_m=[-.2,.2,-.2,.2]),
                     boxes_m=[[-.02,-.02,0,.02,.02,.04]])
        saved = m32.snapshot(world, m32.initialize(world, mass=.25, opened=m32.NAMES))
        pose = np.zeros((101, 7))
        pose[:, 0] = np.interp(np.arange(101), [0, 50, 100], [-.04, -.027, -.04])
        pose[:, 2] = .03
        pose[:, 3] = 1
        path = replay.Motion(pose, np.diff(pose[:, :6], axis=0)*1000, [])
        model = replay.model(saved)
        q, hit = replay.native(model, path)
        self.assertFalse(hit[0] or hit[-1])
        self.assertTrue(hit.any())
        self.assertGreater(q[-1, 0], .001)
        from m51_replay_check import limit_memory
        limit_memory()
        import jax
        rollout = replay.mjx_replay(model, path)
        (pred, contact), (grad, _) = jax.jvp(rollout, (.5,), (1.,))
        np.testing.assert_allclose(pred[:, :3], q[:, :3], atol=.001)
        self.assertTrue(contact.any())
        self.assertTrue(np.isfinite(grad).all())
        self.assertGreater(abs(grad[-1, 0]), 1e-7)
        plus, _ = rollout(.500001)
        minus, _ = rollout(.499999)
        self.assertAlmostEqual(float(grad[-1, 0]), float((plus[-1, 0]-minus[-1, 0])/2e-6), delta=1e-4)

    def test_edge(self):
        import m32
        w = dict(version="m31-rgbd-2", origin_m=[.13, 0, .01],
                 table=dict(schema="m51-table-1", top_m=.01, support_m=[-.1,.1,-.1,.1]),
                 boxes_m=[[-.02,-.02,0,.02,.02,.04]])
        saved = m32.snapshot(w, m32.initialize(w, mass=.25, opened=m32.NAMES))
        path = replay.Motion(np.tile([0,0,.2,1,0,0,0], (101,1)), np.zeros((100,6)), [])
        q, _ = replay.native(replay.model(saved, full=True), path)
        self.assertLess(q[-1, 2], -.03)
        with self.assertRaisesRegex(ValueError, "support"):
            replay.model(saved)
        saved["world"]["origin_m"][2] = .02
        with self.assertRaisesRegex(ValueError, "height"):
            replay.model(saved, full=True)

    @unittest.skipUnless(os.getenv("REPLAY_DATA"), "recorded public sweep")
    def test_recorded(self):
        import m51_replay_check as check
        result = check.verify(os.environ["REPLAY_DATA"])
        for name in ("full", "proxy", "mjx"):
            self.assertTrue(result[name]["repeat"])
            self.assertGreaterEqual(len(result[name]["switches"]), 2)
        self.assertLess(result["solver"]["max_m"], .001)
        self.assertTrue(np.isfinite(result["final_dxyz_dmu"]).all())

    def test_exit_during_replay(self):
        from m51_replay_check import limit_memory
        limit_memory()
        import m32
        w = dict(version="m31-rgbd-2", origin_m=[0,0,0],
                 table=dict(schema="m51-table-1", top_m=0, support_m=[-.1,.049,-.1,.1]),
                 boxes_m=[[-.02,-.02,0,.02,.02,.04]])
        saved = m32.snapshot(w, m32.initialize(w, mass=.25, opened=m32.NAMES))
        pose = np.tile([0.,0,.03,1,0,0,0], (201,1))
        pose[:, 0] = np.linspace(-.04, .04, len(pose))
        v = np.zeros((200,6))
        v[:, 0] = .4
        path = replay.Motion(pose, v, [])
        model = replay.model(saved)
        with self.assertRaisesRegex(ValueError, "support"):
            replay.native(model, path)
        with self.assertRaisesRegex(ValueError, "support"):
            replay.mjx_replay(model, path)(.5)
