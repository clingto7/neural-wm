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


class AuditGate(unittest.TestCase):
    def test_digest_alone_cannot_replace_the_station_audit(self):
        import tempfile
        import hashlib
        import m51_ablation as ab

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"p1-90/paired90/17-0/A"
            folder.mkdir(parents=True)
            panda = Path(__file__)
            ab.freeze(folder, dict(arm="A", actor="script", seed=17, block=ab.BLOCK,
                                   budget_ms=0, frame=0, used=["sense"], allowed=["sense"],
                                   wall_s=1, panda=hashlib.sha256(panda.read_bytes()).hexdigest()))
            rows = syn.budgets(root, panda, root)["runs"]
            self.assertEqual(rows["17-0/A"]["status"], "failed")
            self.assertIn("station.audit", rows["17-0/A"]["failure"])
            self.assertEqual(rows["17-0/B"]["status"], "missing")


class OptimizerReplay(unittest.TestCase):
    def test_only_resource_measurements_may_change(self):
        run = dict(seed=17, seconds=2, trace=[dict(loss=.001, seconds=1)])
        old = syn.optimizer_digest(dict(runs=[run], peak_rss=999, shared_forward_seconds=1))
        run.update(seconds=3)
        run["trace"][0]["seconds"] = 2
        data = dict(runs=[run], peak_rss=888, shared_forward_seconds=5)
        self.assertEqual(old, syn.optimizer_digest(data))
        run["trace"][0]["loss"] = .002
        self.assertNotEqual(old, syn.optimizer_digest(data))

    def test_resource_keys_are_bound_and_must_be_measurements(self):
        pin = syn.optimizer_digest(dict(seconds=0, peak_rss=42))
        self.assertNotEqual(pin, syn.optimizer_digest(dict(seconds=0)))
        for bad in (None, True, -1, "no measurement", float("inf"), float("nan")):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                syn.optimizer_digest(dict(runs=[dict(seconds=bad)]))
