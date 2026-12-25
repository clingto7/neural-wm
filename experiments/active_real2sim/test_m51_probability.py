import os
from pathlib import Path
import unittest

import m51_probability as probability


class ProbabilityTest(unittest.TestCase):
    def test_score_before_learning_from_reset(self):
        result = probability.observe([.5, .5], [[0, 0], [4, 4]], [0, 1])
        self.assertEqual(result["weighted"]["bounds"], [[0, 4], [0, 4]])
        # Mean squared errors 0.5 and 12.5 at sigma=2 px.
        self.assertAlmostEqual(result["posterior"][0], .8175744762)

    def test_compare_to_full_envelope_and_recover_from_collapse(self):
        result = probability.observe([.95, .05], [[0, 0], [100, 100]], [0, 10])
        self.assertEqual(result["weighted"]["coverage"], .5)
        self.assertEqual(result["weighted"]["width_px"], 0)
        self.assertEqual(result["ensemble"]["coverage"], 1)
        self.assertEqual(result["ensemble"]["width_px"], 100)
        self.assertEqual(result["ess"], 1)
        self.assertAlmostEqual(result["posterior"][0], .95)
        self.assertAlmostEqual(result["posterior"][1], .05)

    def test_reject_missing_observation_instead_of_broadcasting(self):
        with self.assertRaises(ValueError):
            probability.observe([.5, .5], [[0, 0], [1, 1]], [0])

    @unittest.skipUnless(os.environ.get("M51_PROB_DATA"), "needs #72 recordings")
    def test_public_sequence(self):
        root = Path(os.environ["M51_PROB_DATA"])
        first, second = probability.run(root / "radar.u5G1Kz", root / "short.bFRSWR")
        self.assertEqual(first["prior"], [.25] * 4)
        self.assertNotEqual(first["posterior"], first["prior"])
        self.assertEqual(second["prior"], first["posterior"])
        self.assertEqual(second["frames"], list(range(4200, 5401, 200)))
        self.assertEqual(len(second["ensemble"]["hits"]), 7)
