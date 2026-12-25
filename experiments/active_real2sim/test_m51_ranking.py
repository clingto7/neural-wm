import unittest

import m51_ranking as ranking


class Ranking(unittest.TestCase):
    def test_tied_prediction_chooses_first_before_truth(self):
        result = ranking.metrics([1, 1, 0], [.2, .8, .8])
        self.assertEqual(result["choice"], 0)
        self.assertFalse(result["hit"])
        self.assertAlmostEqual(result["regret"], .6)
        self.assertAlmostEqual(result["spearman"], -.5)

    def test_invalid_choice_cannot_be_reselected_using_truth(self):
        result = ranking.metrics([1, None, .1], [None, .8, .2])
        self.assertEqual(result["choice"], 0)
        self.assertEqual(result["regret"], .8)
        self.assertFalse(result["hit"])
        self.assertIsNone(result["spearman"])

    def test_failures_and_constant_scores(self):
        failed = ranking.metrics([None, float("nan")], [.3, .7])
        self.assertIsNone(failed["choice"])
        self.assertEqual(failed["regret"], .7)
        unavailable = ranking.metrics([1, 0], [None, None])
        for key in ("hit", "regret", "spearman"):
            self.assertIsNone(unavailable[key])
        tied = ranking.metrics([0, 1], [0, 0])
        self.assertTrue(tied["hit"])
        self.assertIsNone(tied["spearman"])

    def test_rank_visible_footprint_independent_of_contact_extent(self):
        from types import SimpleNamespace
        import numpy as np

        geometry = dict(boxes_m=[[-.25, -.25, 0, .25, .25, .03]],
                        display_m=[[-.02, -.02, 0, .02, .02, .03]])
        pose = np.array([*ranking.GOAL[:2], 0, 1, 0, 0, 0], dtype=float)
        class Bundle:
            def __len__(self):
                return 1

            def world(self, index, budget_s):
                return SimpleNamespace(saved={"world": geometry}, reset=lambda: None,
                                       data=SimpleNamespace(qpos=np.r_[np.zeros(7), pose]))

        result, = ranking.predict(Bundle(), [[]])
        self.assertAlmostEqual(result["region"][0], 1)

    def test_paired_public_fixture(self):
        import os
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as root:
            report = ranking.evaluate(Path(root), Path(os.environ["M4_PANDA"]))
            self.assertEqual(set(report["splits"]), {"dev", "surrogate"})
            for group in report["splits"].values():
                self.assertEqual(len(group["predictions"]), 2)
                self.assertEqual(len(group["actions"]), 7)
                self.assertNotIn("initial", group["actions"])
                for task in ("pose", "region"):
                    truth = group["actual"][task]
                    self.assertIsNone(truth[-1])
                    self.assertIsNotNone(truth[-2])
                    for world in group["predictions"]:
                        scores = world[task]
                        self.assertEqual(len(scores), 7)
                        self.assertIsNone(scores[-1])
                        self.assertTrue(world["errors"][-1])
                        self.assertEqual(ranking.metrics(scores, truth)["pairs"], 6)

    def test_compare_preserves_locked_choices(self):
        world = dict(pose=[1, 0], region=[0, 1], choices=dict(pose=0, region=1))
        actual = dict(pose=[.3, .9], region=[.2, .8])
        result = ranking.compare([world], actual)[0]
        self.assertAlmostEqual(result["pose"]["regret"], .6)
        self.assertTrue(result["region"]["hit"])
        world["choices"]["pose"] = 1
        with self.assertRaises(ValueError):
            ranking.compare([world], actual)
