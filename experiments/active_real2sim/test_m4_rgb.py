import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from m4_package import digest
from m4_rgb_actor import action, encode
from m4_rgb_train import package
from m4_world import World
from m4_vision import Vision


class RGBTest(unittest.TestCase):
    def test_goal_conditioning_and_limits(self):
        weights = [0., -.5, .2, .4, .9]
        left = action(weights, [-1.,1.])
        right = action(weights, [1.,-1.])
        self.assertGreater(left[0], right[0])
        self.assertEqual(left[2], 1.)
        self.assertLess(right[2], 0.)

    def test_deterministic_freeze(self):
        with tempfile.TemporaryDirectory() as output:
            keys = []
            for name in ("first", "second"):
                path = Path(output)/name
                path.mkdir()
                keys.append(package(path, [[-1,-1,0,1,1,1]], np.zeros(5)))
                self.assertEqual(keys[-1], digest(path/"actor.zip"))
            self.assertEqual(keys[0], keys[1])

    @unittest.skipUnless(os.getenv("M4_SPLAT_WORLD"), "requires estimated world")
    def test_visual_estimation(self):
        world = World(os.environ["M4_SPLAT_WORLD"])
        self.addCleanup(world.close)
        world.reset([.012, -.01, 0.])
        with Vision(world, seed=3, randomize=True) as vision:
            for mode in ("native", "mixed"):
                for x in (-.03, .03):
                    frame = vision.capture([x,.14,0.], mode, "region")["top"]
                    pose, features = encode(frame, world.saved["world"]["boxes_m"])
                    np.testing.assert_allclose(pose, [.012, -.01, 0], atol=.005)
                    self.assertGreater(features[0]*x, 0)
