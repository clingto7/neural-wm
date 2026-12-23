"""Optional physics integration tests in the isolated #42 environment."""
import importlib.util
import os
from pathlib import Path
import unittest

import numpy as np


@unittest.skipUnless(os.getenv("PIN_ASSETS") and importlib.util.find_spec("stable_baselines3")
                     and importlib.util.find_spec("pybullet"), "see PINWM.md for PIN_ASSETS")
class PushTests(unittest.TestCase):
    def make(self, delta=.1):
        from pinwm_ppo import Push
        material = dict(mass=.9, inertia=np.diag([.006, .006, .003]),
                        restitution=.1, friction_coefficient=.5)
        env = Push(Path(os.environ["PIN_ASSETS"]), [material]*3, delta)
        self.addCleanup(env.close)
        return env

    def test_seed_replay_and_new_cousin(self):
        env = self.make()
        obs, params = env.reset(seed=10001)
        self.assertFalse(env.client.getClosestPoints(env.obj, env.ee, 0))
        self.assertTrue(env.observation_space.contains(obs))
        self.assertGreater(np.ptp(obs), 0)
        obs2, params2 = env.reset(seed=10001)
        np.testing.assert_array_equal(obs, obs2)
        self.assertEqual(params, params2)
        _, params3 = env.reset()
        self.assertNotEqual(params["sample"], params3["sample"])
        self.assertTrue(.81 <= params3["sample"][1]["mass"] <= .99)

    def test_no_randomization_and_timeout(self):
        env = self.make(delta=0)
        _, a = env.reset(seed=42)
        _, b = env.reset()
        self.assertEqual(a["sample"], b["sample"])
        for i in range(100):
            _, reward, success, timeout, info = env.step(np.zeros(2))
            self.assertAlmostEqual(reward, -info["m"]-info["rad"])
            self.assertFalse(success)
            self.assertEqual(timeout, i == 99)

    def test_motion(self):
        env = self.make()
        _, params = env.reset(seed=10000)
        for _ in range(8):
            _, _, _, _, info = env.step([-.6, -.1])
        self.assertLess(info["xy"][0], params["initial"][0]-.01)
