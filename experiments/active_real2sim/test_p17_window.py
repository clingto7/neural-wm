from dataclasses import FrozenInstanceError, replace
import os
import unittest

import numpy as np

from p17_window import calibrate, replay
from p17_window_check import check, load
from m51_replay import model


@unittest.skipUnless(os.getenv("P17_CONTINUOUS"), "requires public continuous dev capture")
class Window(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = os.environ["P17_CONTINUOUS"]
        data, video, cls.path = load(cls.root)
        cls.rows = data["rows"] + video
        cls.saved = data["saved"]
        cls.world = cls.saved["world"]

    def test_paired(self):
        results = check(self.root)
        first, second, third = results["windows"]
        self.assertEqual(first["start"]["prior_tick"], 0)
        self.assertEqual(third["start"]["prior_tick"], 2700)
        self.assertGreater(np.linalg.norm(second["boundary_xyz_m"]), .001)
        self.assertNotEqual(third["open_start"], third["start"]["xyz_wxyz"])
        self.assertNotEqual(third["open_end"], third["predicted"])
        self.assertEqual(results["rejected_terminal"], "insufficient visible surface")

    def test_wrong_prediction_cannot_move_start(self):
        original = calibrate(self.world, self.rows, 1500, received=1500)
        current = calibrate(self.world, self.rows, 2800, received=2800)
        with self.assertRaises(FrozenInstanceError):
            current.tick = 0
        changed = replace(original, xyz_wxyz=(.15, *original.xyz_wxyz[1:]))
        m = model(self.saved, full=True)
        wrong = replay(m, self.path, changed, 2800)[0][-1]
        self.assertGreater(abs(wrong[0]-current.xyz_wxyz[0]), .05)
        again = calibrate(self.world, self.rows[::-1], 2800, received=2800)
        self.assertEqual(current.pin, again.pin)
        self.assertEqual(replay(m, self.path, again, 2801)[0][0].tolist(),
                         list(current.xyz_wxyz))

    def test_stale(self):
        with self.assertRaisesRegex(ValueError, "stale"):
            calibrate(self.world, self.rows, 2800, received=2801)
        with self.assertRaisesRegex(ValueError, "unsynchronized"):
            calibrate(self.world, self.rows, 2799, received=2799)
