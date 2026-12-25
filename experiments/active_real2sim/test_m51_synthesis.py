import os
from pathlib import Path
import unittest

import m51_synthesis as syn


class Synthesis(unittest.TestCase):
    def test_paired_interval_is_descriptive_and_keeps_object_identity(self):
        pair = syn.paired({"dev": 3, "surrogate": 2}, {"surrogate": 5, "dev": 2})
        self.assertEqual(pair["mean"], -1)
        self.assertEqual(pair["descriptive95"], [-3, 1])
        self.assertIsNone(syn.paired({"dev": 3}, {"dev": 2})["descriptive95"])
        with self.assertRaises(ValueError):
            syn.paired({"dev": 3}, {"surrogate": 2})

    @unittest.skipUnless(os.getenv("M51_RUN91"), "local public fixtures")
    def test_public_replacements(self):
        report = syn.replacements(Path(os.environ["D"])/"p1-88/main.qbT46k/paired")
        self.assertAlmostEqual(report["estimated"]["after"]["mean_mm"]["mean"], .062, places=3)
        self.assertLess(report["estimated"]["truth"]["mean_mm"]["delta"]["dev"], 0)
        self.assertEqual(report["estimated"]["after"]["four_mm"]["mean"], 0)
        self.assertLess(report["collision_iou"]["dev"], 1)

    @unittest.skipUnless(os.getenv("M51_RUN91"), "local public fixtures")
    def test_equal_operators_do_not_imply_equal_improvement(self):
        rows = syn.diagnostics(Path(os.environ["D"]))
        self.assertLess(rows["equal"]["grad-42"]["mse_gain"], 0)
        self.assertGreater(rows["equal"]["free-42"]["mse_gain"], 0)
        self.assertEqual(rows["probability"][1]["weighted"]["coverage"], 0)

    def test_digest_required(self):
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            syn.checked(Path(__file__), "0"*64)

    @unittest.skipUnless(os.getenv("M51_RUN91"), "local public fixtures")
    def test_frozen_budget(self):
        root = Path(os.environ["D"])
        panel = syn.budgets(root, Path(os.environ["M4_PANDA"]), Path(os.environ["TMPDIR"]))
        self.assertEqual(panel["runs"]["17-0/A"]["status"], "no_estimate")
        self.assertAlmostEqual(panel["runs"]["17-0/G"]["metrics"]["friction_pp"], 31.771, places=3)
        self.assertEqual(panel["runs"]["17-0/G"]["metrics"], panel["runs"]["17-0/B"]["metrics"])

    @unittest.skipUnless(os.getenv("M51_RUN91"), "local public fixtures")
    def test_clean_frozen_world(self):
        check = syn.clean_load(Path(os.environ["D"]))
        self.assertEqual(check["frame"], 6400)
        self.assertEqual([x["mu"] for x in check["evaluations"]], [.2, .65])

    @unittest.skipUnless(os.getenv("M51_RUN91"), "local public fixtures")
    def test_verdict_follows_evidence(self):
        root = Path(os.environ["D"])
        r = syn.replacements(root/"p1-88/main.qbT46k/paired")
        d = syn.diagnostics(root)
        verdict = syn.verdict(r, d)
        self.assertEqual(verdict["blind"], "not_run")
        self.assertEqual(verdict["weighted_short_coverage"], "negative")
        self.assertEqual(verdict["truth_always_improves_prediction"], "negative_dev24")
        d["probability"][1]["weighted"]["coverage"] = 1
        self.assertNotEqual(syn.verdict(r, d)["weighted_short_coverage"], "negative")

    def test_failure_even_with_estimate_is_excluded(self):
        for flag in ({"failed": True}, {"error": "timeout"}, {"status": "aborted"}):
            self.assertEqual(syn.run_status(dict(flag, estimate={"world": {}})), "failed")

    @unittest.skipUnless(os.getenv("M51_RUN91"), "local public fixtures")
    def test_interrupted_loop_not_successful(self):
        root = Path(os.environ["D"])
        with self.assertRaisesRegex(ValueError, "terminal"):
            syn.clean_load(root, root/"p1-84/run1/timeout")

    def test_arm_differences_require_same_successful_block(self):
        base = dict(status="scored", actor="script", code="x", menu_sha256="y",
                    seed=17, budget_ms=10000, frame=5600, metrics={"mean_mm": 4})
        other = dict(base, metrics={"mean_mm": 6})
        self.assertEqual(syn.arm_gain(base, other), {"mean_mm": -2})
        for change in (dict(status="failed"), dict(seed=43), dict(frame=5000), dict(code="z")):
            self.assertIsNone(syn.arm_gain(base, dict(other, **change)))
