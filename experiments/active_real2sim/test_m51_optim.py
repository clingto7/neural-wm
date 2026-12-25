import unittest

import m51_optim as optim


class Comparison(unittest.TestCase):
    def test_equal_work_and_strict_descent(self):
        for method in ("free", "grad", "hybrid"):
            result = optim.search(method, 42, .5, (.4, .6), lambda x, grad: (x*x, 2*x if grad else None), equal=True)
            self.assertEqual(result["calls"], {"forward": 6, "jvp": 1})
            self.assertLess(result["mu"], .5)
            self.assertTrue(all(.4 <= e["mu"] <= .6 for e in result["trace"]))
            self.assertEqual(len(result["trace"]), 7)

    def test_bad_gradient_rolls_back_and_hybrid_can_recover(self):
        def score(x, grad):
            if x < .499:
                raise ValueError("outside support")
            return x, -1. if grad else None

        pure = optim.search("grad", 42, .5, (.4, .6), score)
        self.assertEqual(pure["mu"], .5)
        self.assertEqual(pure["stop"], "unstable gradient")
        mixed = optim.search("hybrid", 42, .5, (.4, .6), score)
        self.assertLess(mixed["mu"], .5)
        self.assertEqual(mixed["trace"][4]["error"], "outside support")
        flat = optim.search("free", 42, .5, (.5, .6), lambda x, g: (1., None))
        self.assertFalse(any(e.get("accepted") for e in flat["trace"]))

    def test_public_results(self):
        import json
        import os
        from pathlib import Path

        if "OPT_RUN" not in os.environ:
            self.skipTest("set OPT_RUN to CLI output directory")
        root = Path(os.environ["OPT_RUN"])
        frozen = json.loads((root/"frozen.json").read_text())
        dev = json.loads((root/"dev.json").read_text())
        self.assertEqual(frozen["frame"], 4100)
        self.assertEqual(len(frozen["runs"]), 12)
        self.assertEqual(len(dev["results"]), 12)
        for run, result in zip(frozen["runs"], dev["results"]):
            self.assertAlmostEqual(run["trace"][0]["loss"], .0094487122)
            self.assertAlmostEqual(result["before"]["loss"], .00746491)
            self.assertEqual(result["after"]["mu"], run["mu"])
            self.assertEqual(result["frames"], list(range(4200, 5401, 200)))
            if run["equal"]:
                self.assertEqual(run["calls"], {"forward": 6, "jvp": 1})
            if run["method"] == "grad":
                self.assertEqual(run["mu"], .499)
                self.assertEqual([e["accepted"] for e in run["trace"][-4:]],
                                 [False, True, True, False])
            for key in ("seed", "method", "equal"):
                self.assertEqual(run[key], result[key])
            for kind, count in run["calls"].items():
                self.assertEqual(sum(e["kind"] == kind for e in run["trace"]), count)
        for main, matched in zip(frozen["runs"][:6], frozen["runs"][6:]):
            self.assertFalse(main["equal"])
            self.assertTrue(matched["equal"])
            self.assertEqual(main["mu"], matched["mu"])
            self.assertEqual(main["loss"], matched["loss"])
