import unittest

import m51_ablation as ab


class Ablation(unittest.TestCase):
    def test_zero_budget_never_uses_motion_or_future_evidence(self):
        for arm in ab.ARMS:
            self.assertEqual(ab.plan(arm, 0), ["sense"] + (
                ["world"] if arm in ("B", "C", "D", "E", "F", "G", "traditional") else []))

    def test_diagnostics_and_whole_probe_boundary(self):
        self.assertEqual(ab.plan("G", 5599), ["sense", "world"])
        for arm, extra in zip("CDEFG", [[], ["sensitivity"], ["disagreement"],
                                       ["sensitivity", "disagreement"],
                                       ["sensitivity", "disagreement", "optimize"]]):
            self.assertEqual(ab.plan(arm, 5600), ["sense", "world", *extra, "control", "video"])
        self.assertEqual(ab.plan("observe", 30000), ["sense"])
        self.assertEqual(ab.plan("A", 10000), ["sense", "control"])

    def test_policy_uses_only_enabled_scores(self):
        rows = [dict(sensitivity=1., disagreement=5.), dict(sensitivity=3., disagreement=4.)]
        self.assertEqual(ab.select("D", rows, 17), 1)
        self.assertEqual(ab.select("E", rows, 17), 0)
        self.assertEqual(ab.select("F", rows, 17), 0)
        self.assertEqual(ab.select("G", rows, 17), 1)
        self.assertEqual(ab.select("C", [{}, {}], 17), 0)

    def test_observation_only_records_real_calls(self):
        class Station:
            def call(self, op):
                if op == "sense":
                    return {"frame": 0}
                raise AssertionError(op)

        row = ab.run(Station(), "observe", 10000, 17, [], None)
        self.assertEqual(row["used"], ["sense"])
        self.assertEqual(row["frame"], 0)
        self.assertNotIn("mu", row)

    def test_failed_control_does_not_claim_video(self):
        class Reject:
            def call(self, op, **kwargs):
                return {"frame": 0} if op == "sense" else {"ok": False}

        menu = [[dict(op="trajectory", points=[dict(frame=5600)])]]
        row = ab.run(Reject(), "A", 10000, 17, menu, None)
        self.assertIn("rejected", row["failure"])
        self.assertEqual(row["used"], ["sense", "control"])

    def test_freeze_rejects_modified_result(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ab.freeze(folder, {"frame": 0})
            self.assertEqual(ab.read(folder)["frame"], 0)
            (folder/"result.json").write_text("{}")
            with self.assertRaises(ValueError):
                ab.read(folder)

    def test_only_public_block_can_run(self):
        with self.assertRaises(ValueError):
            ab.collect(None, None, 24, 30000)

    def test_partial_curve_never_fills_missing_or_scores_no_world(self):
        import m51_ablation_report as report
        rows = report.curve([dict(arm="A", seed=17, budget_ms=0, actor="script",
                                  frame=0, used=["sense"], wall_s=1)])
        self.assertEqual(len(rows), 99)
        self.assertNotIn("mu_error_pct", rows[0])
        self.assertEqual(sum(r["status"] == "missing" for r in rows), 98)

    def test_pairs_require_matching_inputs_and_success(self):
        import m51_ablation_report as report
        c = dict(actor="script", arm="C", seed=17, budget_ms=10000, menu_sha256="abc",
                 code="1", panda="2", wall_s=3, mu_error_pct=30)
        d = dict(c, arm="D", wall_s=7, mu_error_pct=20)
        self.assertEqual(report.pairs(report.curve([c, d]))[0]["delta_mu_pp"], -10)
        for change in [dict(code="3"), dict(failure="timeout")]:
            self.assertFalse(report.pairs(report.curve([c, dict(d, **change)])))

    def test_external_freezes_separate_actor_and_check_budget(self):
        import tempfile
        from pathlib import Path
        import m51_ablation_report as report
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder/"artifact"
            path.write_text("external")
            row = dict(issue=81, actor="online_agent", arm="G", seed=17, budget_ms=10000,
                       block=ab.BLOCK, frame=9999, used=["sense"], wall_s=1,
                       artifact="artifact", sha256=ab.digest(path))
            ab.freeze(folder, row)
            self.assertEqual(report.external(folder)["actor"], "online_agent")
            path.write_text("changed")
            with self.assertRaises(ValueError):
                report.external(folder)
            path.write_text("external")
            other = folder/"other"
            other.mkdir()
            (other/"artifact").write_text("external")
            ab.freeze(other, dict(row, frame=10001))
            with self.assertRaises(ValueError):
                report.external(other)

    def test_truth_is_evaluator_only_and_failed_runs_keep_cost(self):
        import m51_ablation_report as report
        row = dict(frame=0, mu=.5, wall_s=3, used=["sense", "world"])
        end = dict(frame=0, contact_ticks=0)
        self.assertAlmostEqual(report.diagnose(row, .4, end)["mu_error_pct"], 25)
        failed = report.diagnose(dict(row, failure="stalled"), .4, end)
        self.assertNotIn("mu_error_pct", failed)
        self.assertEqual(failed["wall_s"], 3)
        self.assertNotIn("mu_error_pct", row)

    def test_empty_index_distinguishes_missing_external_sources(self):
        import tempfile
        from pathlib import Path
        import m51_ablation_report as report
        with tempfile.TemporaryDirectory() as tmp:
            index = report.build(Path(tmp), [17], [])
            self.assertEqual(index["missing_external"], [81, 84])
            self.assertEqual(index["pairs"], [])
            self.assertEqual(len(index["rows"]), 99)

    def test_curve_keeps_failure_denominator_and_omits_partial_error_mean(self):
        import m51_ablation_report as report
        ok = dict(arm="C", seed=17, budget_ms=10000, actor="script", wall_s=5,
                  actual_ms=5600, mu_error_pct=25, status="ok")
        failed = dict(arm="C", seed=43, budget_ms=10000, actor="script", wall_s=1,
                      failure="incident", status="failed")
        point = report.aggregate([ok, failed])[0]
        self.assertEqual(point["failed"], 1)
        self.assertEqual(point["wall_s_mean"], 3)
        self.assertNotIn("mu_error_pct_mean", point)

    def test_audit_hash_and_incomplete_tool_trace(self):
        import json
        import tempfile
        from pathlib import Path
        import m51_ablation_report as report
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ab.freeze(folder, dict(seed=17, arm="B", actor="script", frame=0, budget_ms=0,
                                   block=ab.BLOCK, wall_s=1, used=["sense"], allowed=["sense", "world"]))
            audit = folder/"station.audit"
            session = dict(event="session", fixture="m5.1", profile="B", split="dev",
                           asset=dict(generator="notched-1"), seed=24, engine="mujoco",
                           budget_s=.001, friction=.4)
            end = dict(event="end_exploration", frame=0, contact_ticks=0)
            audit.write_text("".join(json.dumps(dict(lifecycle=e))+"\n" for e in (session, end)))
            row = report.summary(folder, 17, 0, "B")
            self.assertIn("failure", row)
            self.assertEqual(row["audit_sha256"], ab.digest(audit))

    def test_index_explains_unpaired_versions(self):
        import m51_ablation_report as report
        c = dict(actor="script", arm="C", seed=17, budget_ms=10000, menu_sha256="abc",
                 code="1", panda="2", wall_s=3)
        d = dict(c, arm="D", menu_sha256="other")
        skipped = []
        report.pairs(report.curve([c, d]), skipped)
        self.assertIn(dict(seed=17, budget_ms=10000, contrast="D-C",
                           reason="menu_sha256"), skipped)

    def test_baseline_costs_do_not_manufacture_world_metrics(self):
        import m51_ablation_report as report
        row = dict(actor="script", seed=17, budget_ms=30000, menu_sha256="fixed",
                   code="1", panda="2", wall_s=3)
        rows = report.curve([dict(row, arm=arm) for arm in ("observe", "script", "random")]
                            + [dict(row, arm="G", wall_s=40, mu_error_pct=30)])
        contrasts = report.pairs(rows)
        self.assertEqual({p["contrast"] for p in contrasts}, {"G-observe", "G-script", "G-random"})
        for p in contrasts:
            self.assertEqual(p["delta_wall_s"], 37)
            self.assertNotIn("delta_mu_pp", p)

    def test_anonymous_external_results_cannot_be_attributed(self):
        import tempfile
        from pathlib import Path
        import m51_ablation_report as report
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            artifact = folder/"score"
            artifact.write_text("diagnosis")
            ab.freeze(folder, dict(issue=84, actor="script", block=ab.BLOCK, seed=17,
                                   budget_ms=0, frame=0, used=[], wall_s=0,
                                   artifact="score", sha256=ab.digest(artifact)))
            with self.assertRaises(ValueError):
                report.external(folder)


class IncompleteBatch(unittest.TestCase):
    def test_bad_rows_do_not_abort_other_seeds(self):
        import tempfile
        from pathlib import Path
        import m51_ablation_report as report
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in ab.SEEDS:
                folder = root/f"{seed}-0"/"A"
                folder.mkdir(parents=True)
                ab.freeze(folder, dict(seed=seed, arm="A", actor="script", frame=0,
                                       budget_ms=0, block=ab.BLOCK, wall_s=1,
                                       used=["sense"], allowed=["sense"]))
            (root/"43-0/A/result.json").write_text("{}")
            (root/"71-0/A/sha256").unlink()
            index = report.build(root, ab.SEEDS, [])
            bad = [r for r in index["rows"] if r["status"] == "failed"]
            self.assertEqual(len(bad), 3)
            self.assertIn("station.audit", bad[0]["failure"])
            self.assertIn("changed freeze", bad[1]["failure"])
            self.assertIn("sha256", bad[2]["failure"])
            self.assertEqual(index["pairs"], [])
