import unittest

import numpy as np

import m51_fusion as fusion


class Fusion(unittest.TestCase):
    def test_return_moved_notch_to_initial_coordinates(self):
        boxes = [[0, 0, 0, 0.06, 0.02, 0.03], [0, 0.02, 0, 0.02, 0.04, 0.03]]
        moved = [[-0.02, 0, 0, 0, 0.06, 0.03], [-0.04, 0, 0, -0.02, 0.02, 0.03]]
        ref = dict(origin_m=[0.1, 0.2, 0], boxes_m=boxes)
        current = dict(origin_m=[0.2, 0.3, 0], boxes_m=moved)
        transform, score = fusion.register(ref, current)
        self.assertAlmostEqual(score, 1)
        np.testing.assert_allclose(transform @ [0.16, 0.32, 0, 1], [0.12, 0.24, 0, 1])

    def test_occluded_invalid_and_offscreen_are_unknown(self):
        points = [[0, 0, 0.4], [0, 0, 0.5], [0, 0, 0.6], [0.5, 0, 0.5], [2, 0, 0.5]]
        camera = dict(K=np.eye(3), world_T_camera=np.eye(4))
        labels = fusion.classify(points, camera, np.array([[0.5, np.nan]]))
        self.assertEqual(labels.tolist(), [-1, 1, 0, 0, 0])

    def test_sweep_keeps_partial_evidence_and_selects_layers_independently(self):
        from test_m51_scene import frame

        rows = [frame(), frame(1)]
        for i, row in enumerate(rows):
            row["frame"] = 100 * i
            row["top"]["time_s"] = row["encoder"]["time_s"] = i / 10
            row["wrist"] = row["top"]
        result = fusion.fuse(rows)
        self.assertEqual(result["views"][-1]["frame"], 100)
        self.assertGreater(result["covered"], 0)
        self.assertGreaterEqual(result["combined_known"], result["top_known"])
        single = fusion.select(result, display=False, collision=False)
        mixed = fusion.select(result, display=True, collision=False)
        self.assertEqual(single["world"]["boxes_m"], mixed["world"]["boxes_m"])
        self.assertNotEqual(single["world"]["display_m"], mixed["world"]["display_m"])
        self.assertEqual(
            fusion.select(result, False, True)["world"]["display_m"],
            single["world"]["display_m"],
        )

    def test_repeated_clear_rays_carve_without_surface_hits(self):
        from m22_sensors import raw
        from test_m51_scene import frame

        depth = np.zeros((100, 100), "<f4")
        depth[:, 65:] = 1.1
        rows = [frame(), frame()]
        for i, row in enumerate(rows):
            row["frame"] = i * 100
            row["top"]["time_s"] = row["encoder"]["time_s"] = i / 10
            row["wrist"] = dict(row["top"], depth_m=raw(depth))
        result = fusion.fuse(rows)
        self.assertFalse(np.any(result["hits"]))
        self.assertNotEqual(result["collision"], result["initial"]["world"]["boxes_m"])
        self.assertEqual(result["display"], result["collision"])

    def test_exported_display_does_not_collide(self):
        import os
        import tempfile
        from pathlib import Path
        from test_m51_scene import frame
        from m4_world import World

        row = frame()
        row["wrist"] = row["top"]
        saved = fusion.select(fusion.fuse([row]))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "world"
            fusion.export(saved, os.environ["M4_PANDA"], out)
            model = World(out).model
            geom = model.geom("display_0")
            self.assertEqual(geom.contype + geom.conaffinity, 0)
            self.assertNotIn(geom.id, model.pair_geom1)
            self.assertNotIn(geom.id, model.pair_geom2)
            self.assertEqual(model.geom("solid_0").rgba[3], 0)

    def test_scoring_retains_misses_and_signed_early_contacts(self):
        from m51_fusion_check import metrics
        import shapely as sh

        w = dict(
            origin_m=[0.01, 0, 0],
            boxes_m=[[0, 0, 0, 0.02, 0.02, 0.03]],
            display_m=[[0, 0, 0, 0.01, 0.02, 0.03]],
        )
        truth = sh.box(0, 0, 0.02, 0.02)
        score = metrics(w, truth, 0.04, 10, 7)
        self.assertAlmostEqual(score["display_iou"], 0.5)
        self.assertAlmostEqual(score["collision_iou"], 1 / 3)
        self.assertAlmostEqual(score["height_bias_mm"], -10)
        self.assertEqual(score["contact_bias_ms"], -3)
        self.assertIsNone(metrics(w, truth, 0.04, 10, None)["contact_bias_ms"])
