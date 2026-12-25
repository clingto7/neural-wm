import os
import unittest
from pathlib import Path


class MPC(unittest.TestCase):
    @unittest.skipUnless(os.getenv("BUNDLE"), "set BUNDLE to #83 fixture")
    def test_paired_worlds_predict_different_motion(self):
        from m51_mpc import compile_models
        root = Path(os.environ["BUNDLE"])
        a, b = compile_models(root, (root.parent/"sha256").read_text().strip())
        self.assertEqual(a["commands_m"], b["commands_m"])
        self.assertEqual(a["ticks"], b["ticks"])
        self.assertGreater(min(a["motion_m"]), 0)
        self.assertNotEqual(a["motion_m"], b["motion_m"])

    def test_replan_uses_remaining_distance_and_world(self):
        from m51_mpc_policy import plan
        model = dict(commands_m=[-.02, .04], motion_m=[.05, .11])
        goal = dict(center_m=[.15, 0], half_width_m=.12)
        first = plan(model, [0, 0], goal, 2)
        self.assertEqual(first["end_m"], [.04, 0])
        self.assertAlmostEqual(plan(model, [.10, 0], goal, 1)["end_m"][0], .08)
        model["motion_m"] = [.15, .21]
        self.assertEqual(plan(model, [0, 0], goal, 2)["end_m"], [-.02, 0])

    @unittest.skipUnless(os.getenv("MPC_RUN"), "set MPC_RUN for real P0 acceptance")
    def test_isolated_pair(self):
        import json
        from m51_mpc import run
        root = Path(os.environ["BUNDLE"])
        out = Path(os.environ["MPC_RUN"])
        run(root, (root.parent/"sha256").read_text().strip(), out, 91)
        rows = json.loads((out/"paired.json").read_text())["attempts"]
        self.assertEqual([(r["case"], r["trial"]) for r in rows],
                         [(0, 1), (1, 1), (0, 2)]*2)
        for a, b in zip(rows[:3], rows[3:]):
            self.assertEqual(a["initial"], b["initial"])
            self.assertEqual(a["goal"], b["goal"])
        for row in rows:
            self.assertEqual(row["candidates"], [12, 3])
            self.assertTrue(row["clock_ok"])
            self.assertEqual(len(row["tcp_error_m"]), 4)
            self.assertGreater(row["frame"], 7000)
            self.assertTrue(0 <= row["metric"] <= 1.000001)
            self.assertGreater(row["wall_s"], 7)

    def test_retry_cannot_inflate_first_success(self):
        from m51_mpc import summarize
        rows = [dict(trial=1, metric=.6, success=False),
                dict(trial=1, metric=1., success=True),
                dict(trial=2, metric=1., success=True)]
        self.assertEqual(summarize(rows), dict(first_success_rate=.5,
                         first_mean_coverage=.8, retries=1, retry_successes=1))

    def test_late_feedback_reserves_shutdown_time(self):
        from m51_mpc_policy import deadline
        self.assertEqual(deadline(6521), 7500)
        with self.assertRaises(ValueError):
            deadline(7499)
