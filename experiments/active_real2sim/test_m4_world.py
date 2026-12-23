import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from m32 import initialize, snapshot
from m4_world import export, World
from m4_world_check import capture

PANDA = Path(os.environ.get("M4_PANDA", Path.home()/"ws/asid/env/robot/inverse_kinematics/franka/panda.xml"))


@unittest.skipUnless(PANDA.is_file(), "provide M4_PANDA")
class WorldTest(unittest.TestCase):
    def test_portable(self):
        world = dict(version="m31-rgbd-2", origin_m=[0.,0.,0.],
                     boxes_m=[[-.05,-.08,0.,.05,.08,.04]])
        saved = snapshot(world, initialize(world, mass=.2, opened=[]))
        with tempfile.TemporaryDirectory() as root:
            a = Path(root)/"a"
            b = Path(root)/"b"
            export(saved, PANDA, a)
            a.rename(b)
            w = World(b)
            self.assertEqual(w.saved, saved)
            self.assertEqual(w.model.npair, 2)
            self.assertEqual(w.model.nq, 14)
            self.assertNotIn(str(PANDA.parent), (b/"world.xml").read_text())
            self.assertNotIn("weight", (b/"world.xml").read_text())
            w.reset([.04,.02,.1])
            np.testing.assert_array_equal(w.data.qpos[7:9], [.04,.02])
            self.assertTrue(w.execute(dict(op="trajectory", level="L0", waypoints=[
                dict(steps=50, target=w.data.qpos[:7].tolist())]))["ok"])
            a, _ = capture(w, False)
            b_rows, _ = capture(w, False)
            np.testing.assert_array_equal(a, b_rows)
            self.assertGreater(a[-1,12], .005)
            (b/"snapshot.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "asset mismatch"):
                World(b)
