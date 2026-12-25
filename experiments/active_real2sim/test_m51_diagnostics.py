import unittest

import numpy as np

from m51_diagnostics import diagnose


class Diagnostics(unittest.TestCase):
    def test_scale_and_noise(self):
        def predict(p):
            return np.array([4*p["mass"], p["mu"]]), []

        result = diagnose(predict, dict(mass=.2, mu=.5), dict(mass=.01, mu=.1), [.01, .2])
        np.testing.assert_allclose(result["response"], [4, .5])
        self.assertEqual(result["rank"], 1)

    def test_strong_but_coupled(self):
        def predict(p):
            return [10*(p["a"]+p["b"])], []

        result = diagnose(predict, dict(a=0, b=0), dict(a=1, b=1), 1)
        self.assertEqual(result["response"], [10, 10])
        self.assertEqual(result["rank"], 1)
        np.testing.assert_allclose(np.abs(result["directions"][1]), [2**-.5]*2)
        self.assertAlmostEqual(result["checks"][1]["observed"], 0)

    def test_only_combined_step_switches_contact(self):
        def predict(p):
            hit = p["a"]+p["b"] > 1.2
            return [5*(p["a"]+p["b"])+10*hit], [hit]

        result = diagnose(predict, dict(a=0, b=0), dict(a=1, b=1), 1)
        self.assertIsNone(result["rank"])
        self.assertTrue(result["checks"][0]["switch"])
        self.assertAlmostEqual(result["checks"][0]["error"], 10)

    def test_invalid_units(self):
        for step, sigma in [(0, 1), (1, -1), (1, float("inf"))]:
            with self.assertRaises(ValueError):
                diagnose(lambda p: ([0], []), {"x": 0}, {"x": step}, sigma)

    def test_public_candidate(self):
        import os
        import json
        from pathlib import Path

        if "M51_CAPTURE" not in os.environ:
            self.skipTest("requires dev 24 public capture")
        from m51_diagnostics import candidate

        root = Path(os.environ["M51_CAPTURE"])
        saved = json.loads((root/"world/snapshot.json").read_text())
        actions = json.loads((root/"actions.json").read_text())
        result = candidate(saved, actions[:1], os.environ["M4_PANDA"],
                           dict(mass=.025, table_friction=.05))
        print(1800, json.dumps(result), flush=True)
        self.assertEqual(result["rank"], 0)
        for end in (4700, 5400):
            report = candidate(saved, actions, os.environ["M4_PANDA"],
                               dict(mass=.025, table_friction=.05), through=end)
            print(end, json.dumps(report), flush=True)
            self.assertTrue(any(report["axis_switch"]))
            self.assertIsNone(report["rank"])

        import m51_params
        import m51_scene

        box = dict(saved["world"], boxes_m=[[-.05, -.05, 0, .05, .05, .05]])
        scales = dict(mass=.06, table_friction=.05)
        estimate = m51_params.initialize(box, mass=.6, opened=list(scales))
        coupled = candidate(estimate, m51_scene.probe(estimate), os.environ["M4_PANDA"], scales)
        print("box", json.dumps(coupled), flush=True)
        self.assertGreater(min(coupled["response"]), 1)
        self.assertGreater(coupled["singular"][0], 1)
        self.assertLess(coupled["singular"][1], 1)
        self.assertIsNone(coupled["rank"])

    def test_steady_sliding_estimate(self):
        # Constant-speed sliding, joint deflection from friction torque.
        def predict(p):
            torque = .2 * p["mass"] * 9.81 * p["table_friction"]
            return [torque/50], [True]

        result = diagnose(predict, dict(mass=.6, table_friction=.5),
                          dict(mass=.06, table_friction=.05), .0008)
        np.testing.assert_allclose(result["response"], [1.4715]*2)
        self.assertEqual(result["rank"], 1)
        self.assertLess(result["checks"][1]["observed"], .08)

    def test_invalid_local_region_cannot_silently_become_uniform(self):
        import os
        import m51_scene
        from test_m51_scene import frame
        from m51_diagnostics import candidate

        saved = m51_scene.estimate(frame())
        saved["attributes"] = {"table_mu": {"9999": .08}}
        with self.assertRaisesRegex(ValueError, "local override"):
            candidate(saved, m51_scene.probe(saved), os.environ["M4_PANDA"],
                      {"mass": .01}, through=10)
