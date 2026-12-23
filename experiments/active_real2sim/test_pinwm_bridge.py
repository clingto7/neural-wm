"""Public RGB adapter contract, independent of station geometry or dynamics."""
import base64
import unittest

import numpy as np

from pinwm_bridge import canonical, frame, predict


def top_view(dx):
    image = np.zeros((160, 160, 3), np.uint8)
    image[75:85, 75:85, 0] = 220
    image[45:55, 75+dx:85+dx, 1:] = 220

    def packet(array):
        return dict(shape=list(array.shape), dtype=array.dtype.str,
                    data=base64.b64encode(array).decode())

    return dict(rgb=packet(image), depth_m=packet(np.zeros((160, 160), "<f4")),
                K=[[160, 0, 80], [0, 160, 80], [0, 0, 1]],
                world_T_camera=[[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, .8], [0, 0, 0, 1]])


class BridgeTests(unittest.TestCase):
    def test_goal_conditioning_and_scale(self):
        for dx in (-10, 0, 10):
            top = top_view(dx)
            origin, rotation, forward = frame(top)
            np.testing.assert_allclose(origin, [0., 0.])
            np.testing.assert_allclose(np.linalg.det(rotation), 1.)
            np.testing.assert_allclose(forward, np.array([dx, 30])/np.hypot(dx, 30))
            np.testing.assert_allclose(rotation @ [-45, -25], forward*np.hypot(45, 25), atol=1e-10)
            obs = canonical(top, origin, rotation)
            self.assertEqual(obs.shape, (3, 48, 48))
            self.assertEqual(obs.dtype, np.uint8)
            self.assertEqual(obs[0, 24, 24], 220)

    def test_missing_color_support(self):
        top = top_view(10)
        top["rgb"]["data"] = base64.b64encode(bytes(160*160*3)).decode()
        with self.assertRaises(ValueError):
            frame(top)

    def test_small_network_action_clipping(self):
        w = {}
        for i, shape in enumerate(((1, 3, 8, 8), (1, 1, 4, 4), (1, 1, 3, 3), (2, 4), (2, 2))):
            w[f"w{i}"] = np.zeros(shape)
            w[f"b{i}"] = np.ones(shape[0])
        w["b4"] = np.array([2., -.5])
        np.testing.assert_allclose(predict(w, np.zeros((3, 48, 48))), [1., -.5])


class ActorTests(unittest.TestCase):
    def test_goal_features_and_stroke_units(self):
        from pinwm_actor import commands, endpoints, features, observe
        shape = dict(width=.2, length=.2, thickness=.05, stem=.05, height=.04)
        obj, x = observe(top_view(10), shape, "region")
        np.testing.assert_allclose(x, features(obj, np.array([.05,.15])))
        _, pose = observe(top_view(10), shape, "pose")
        self.assertLess(pose[1],x[1])
        cmd = commands(obj, [-2, 2])
        self.assertEqual(cmd["level"], "L1")
        self.assertEqual(sum(r["steps"] for r in cmd["waypoints"]), 8000)
        start, end = endpoints(obj, [-1.,1.])
        np.testing.assert_allclose(cmd["waypoints"][1]["target"],[*start,.029])
        np.testing.assert_allclose(cmd["waypoints"][2]["target"],[*end,.029])

    def test_repeatable_bullet_and_red_geometry(self):
        import importlib.util
        if not importlib.util.find_spec("pybullet"):
            self.skipTest("requires isolated PIN environment")
        from pinwm_identify import Bullet, geometry
        y,x = np.mgrid[-.099:.1:.002,-.099:.1:.002]
        mask = (y>.05) | (np.abs(x)<.025)
        shape = geometry(np.stack([x[mask],y[mask],np.full(mask.sum(),.04)],axis=1))
        self.assertAlmostEqual(shape["length"], .2, delta=.01)
        self.assertAlmostEqual(shape["stem"], .05, delta=.01)
        world = Bullet(shape)
        self.addCleanup(world.close)
        positions = []
        for _ in range(2):
            world.reset([0.,0.],dict(cx=0.,cy=.03,table=.4,tool=.5,mass=.22))
            tool = np.linspace([0.,-.16,.029],[0.,-.02,.029],301)
            for a,b in zip(tool,tool[1:]):
                world.tick(a,b)
            positions.append(world.pose()[0])
        np.testing.assert_allclose(*positions)
        self.assertGreater(positions[0][1],.04)
