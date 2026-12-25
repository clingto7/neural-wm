import os
import json
from pathlib import Path
import unittest

import numpy as np

from m51_disagreement import compare


class Disagreement(unittest.TestCase):
    def test_only_shared_visible_relief_above_uncertainty_per_second(self):
        a = np.array([.01, np.nan, 0])
        b = np.array([.02, .05, 0])
        result = compare(a, b, noise_m=.003, residual_m=.004, cost_s=2)
        self.assertEqual(result["visible"], 1)
        self.assertAlmostEqual(result["score"], .25)

    def test_occlusion_is_missing_and_small_or_identical_signals_abstain(self):
        from m51_disagreement import relief
        a = relief(np.array([.71, .76, .3, 0]), .76, .05)
        np.testing.assert_allclose(a, [.05, 0, np.nan, np.nan])
        for b in (a, a*1.01, np.full_like(a, np.nan)):
            result = compare(a, b, noise_m=.001, residual_m=0, cost_s=1)
            self.assertEqual(result["score"], 0)
        self.assertIsNone(result["rms_m"])

    def test_mixed_pair_does_not_claim_physical_identification(self):
        from m51_disagreement import rank
        a = dict(world=dict(origin_m=[0], boxes_m=[1]), belief=dict(values=dict(mass=1)))
        b = dict(world=dict(origin_m=[1], boxes_m=[2]), belief=dict(values=dict(mass=2)))
        result = rank(dict(x=a, y=b), dict(x=np.array([.01]), y=np.array([.03])),
                      dict(x=.02, y=.001), cost_s=1)
        self.assertEqual(result["pairs"][0]["changes"], ["geometry", "registration", "physics"])
        self.assertEqual(result["score"], 0)

    @unittest.skipUnless(os.getenv("M51_77"), "requires #75 and graphics")
    def test_identical_executable_worlds(self):
        from m51_disagreement import candidate
        from m51_scene import probe
        saved = json.loads(Path(os.environ["M51_77"]).read_text())["members"]["w2"]
        result, videos = candidate(dict(a=saved, b=saved), probe(saved)[:1],
                                   os.environ["M4_PANDA"], [100], dict(a=0, b=0))
        self.assertEqual(result["cost_s"], 1.8)
        self.assertGreater(result["pairs"][0]["visible"], 100)
        self.assertEqual(result["score"], 0)
        np.testing.assert_equal(videos["a"], videos["b"])

    def test_new_video_can_reverse_prediction_preference(self):
        from m51_disagreement import errors
        videos = dict(x=np.array([.01]), y=np.array([.03]))
        self.assertEqual(errors(videos, np.array([.03]))["y"], 0)
        self.assertAlmostEqual(errors(videos, np.array([.03]))["x"], .02)
        with self.assertRaises(ValueError):
            errors(videos, np.array([np.nan]))

    def test_refuse_state_already_fit_to_short_video(self):
        from m51_disagreement import check
        with self.assertRaisesRegex(ValueError, "v1"):
            check(dict(history=["long", "short"]), None, None, None)

    def test_bad_history_cannot_silently_raise_score(self):
        from m51_disagreement import rank
        saved = dict(world=dict(origin_m=[0], boxes_m=[1]), belief=dict(values={}))
        with self.assertRaises(ValueError):
            rank(dict(x=saved, y=saved), dict(x=np.array([.01]), y=np.array([.03])),
                 dict(x=0, y=float("nan")), cost_s=1)
