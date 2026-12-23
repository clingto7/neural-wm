import os
from pathlib import Path
import unittest

import numpy as np

from m4_vision import Vision, composite
from m4_world import World
from target_client import decode_camera


class SplatTest(unittest.TestCase):
    def test_occlusion_and_order(self):
        K = np.array([[100,0,2],[0,100,2],[0,0,1]])
        rgb = np.zeros((5,5,3), dtype=np.uint8)
        depth = np.full((5,5), .7)
        xyz = np.array([[0,0,.4],[0,0,.5],[0,0,.8],[0,0,-1]])
        colors = np.array([[100,0,0],[0,100,0],[0,0,100],[255,255,255]])
        out, z = composite(rgb, depth, xyz, colors, K)
        np.testing.assert_array_equal(out[2,2], [85,13,0])
        self.assertAlmostEqual(z[2,2], .4)
        other, _ = composite(rgb, depth, xyz[::-1], colors[::-1], K)
        np.testing.assert_array_equal(out, other)
        depth[2,2] = .3
        out, z = composite(rgb, depth, xyz, colors, K)
        np.testing.assert_array_equal(out[2,2], 0)
        self.assertEqual(z[2,2], .3)


@unittest.skipUnless(os.getenv("M4_SPLAT_WORLD"), "requires exported splat world")
class CaptureTest(unittest.TestCase):
    def test_pair(self):
        w = World(Path(os.environ["M4_SPLAT_WORLD"]))
        self.addCleanup(w.close)
        q = w.data.qpos.copy()
        goal = [0., .14, .15]
        with Vision(w, 6, True) as v:
            first = v.capture(goal)
            native = v.capture(goal, mode="native")
            other = v.capture(goal, task="region")
            v.reset(7)
            rand = v.capture(goal)
            v.reset(6)
            self.assertEqual(first, v.capture(goal))
            for camera in ("top", "wrist"):
                self.assertEqual(first[camera]["K"], native[camera]["K"])
                self.assertEqual(first[camera]["world_T_camera"], native[camera]["world_T_camera"])
                self.assertEqual(first[camera]["depth_m"], rand[camera]["depth_m"])
                self.assertNotEqual(first[camera]["rgb"], rand[camera]["rgb"])
                self.assertNotEqual(first[camera]["depth_m"], native[camera]["depth_m"])
            def cyan(packet):
                rgb, _ = decode_camera(packet["top"])
                r, g, b = rgb.astype(float).transpose(2, 0, 1)
                return ((g-r > 60) & (b-r > 60)).sum()
            self.assertGreater(cyan(first), 300)
            self.assertGreater(cyan(other), cyan(first))
        np.testing.assert_array_equal(q, w.data.qpos)
        self.assertEqual(w.data.time, 0.)
