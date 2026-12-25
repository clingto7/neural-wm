import json
import os
from pathlib import Path
import unittest

import m51_ensemble as ensemble
import m51_params


class EnsembleTest(unittest.TestCase):
    def test_selection_and_reset(self):
        saved, _ = m51_params.example()
        state = ensemble.initialize(saved, [.8, .4, .2])
        def score(world):
            return [abs(world["belief"]["values"]["table_friction"] - .4)]

        result = ensemble.advance(state, "a", score, tolerance=.21)
        self.assertEqual(result["best"], "w1")
        self.assertEqual(set(result["members"]), {"w1", "w2"})
        self.assertEqual(result["audit"]["w0"]["decision"], "prune")
        snapshot = ensemble.reset(result)
        snapshot["belief"]["values"].clear()
        self.assertEqual(ensemble.reset(result)["belief"]["values"]["table_friction"], .4)
        self.assertEqual(ensemble.reset(result, "w2")["parameters"]["table_friction"]["unit"], "1")
        self.assertEqual(len(state["members"]), 3)

    def test_joint_refit_preserves_prefix_and_measures_forgetting(self):
        saved, _ = m51_params.example()
        initial = ensemble.initialize(saved, [.4, .8])
        def score(world):
            mu = world["belief"]["values"]["table_friction"]
            return [abs(mu-.4), 3*abs(mu-.5)]

        first = ensemble.advance(initial, "a", lambda w: score(w)[:1])
        second = ensemble.advance(first, "b", score)
        self.assertEqual(second["history"], ["a", "b"])
        self.assertEqual(first["history"], ["a"])
        self.assertAlmostEqual(second["prediction"], .3)
        self.assertAlmostEqual(second["forgetting"], .025)
        self.assertAlmostEqual(second["audit"]["w0"]["losses"][1], .225)
        self.assertEqual(first["audit"]["w0"]["decision"], "rollback")
        with self.assertRaises(ValueError):
            ensemble.advance(first, "a", score)
        with self.assertRaises(ValueError):
            ensemble.advance(initial, "a", score)
        with self.assertRaises(ValueError):
            ensemble.advance(first, "b", lambda w: [0, float("nan")])

    def test_export_rejects_unranked_prior(self):
        saved, _ = m51_params.example()
        with self.assertRaisesRegex(ValueError, "unranked"):
            ensemble.export(ensemble.initialize(saved), None, None)

    @unittest.skipUnless(os.getenv("M51_RUN"), "requires fresh experiment output")
    def test_public_sequence(self):
        root = Path(os.environ["M51_RUN"])
        data = Path(os.environ["D"])/"p1-72"
        ensemble.run(data/"radar.u5G1Kz", data/"short.bFRSWR", root)
        first, second = [json.loads((root/v/"state.json").read_text()) for v in ("v1", "v2")]
        self.assertEqual(len(first["history"]), 1)
        self.assertEqual(second["history"][:1], first["history"])
        self.assertGreaterEqual(len(second["members"]), 2)
        self.assertEqual(second["prediction"],
                         second["audit"][first["best"]]["trials"][0]["losses"][1])
        for v, state in zip(("v1", "v2"), (first, second)):
            self.assertEqual(json.loads((root/v/"best"/"snapshot.json").read_text()),
                             ensemble.reset(state))
