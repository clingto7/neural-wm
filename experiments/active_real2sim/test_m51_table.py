import unittest

import numpy as np

from m22_sensors import raw
from m51_table import estimate


def observation():
    depth = np.full((100, 120), 3, dtype="<f4")
    depth[10:80, 20:110] = 1
    return dict(frame=0, top=dict(
        time_s=0, depth_m=raw(depth), rgb=raw(np.zeros((100, 120, 3), np.uint8)),
        K=[[100, 0, 60], [0, 100, 50], [0, 0, 1]],
        world_T_camera=np.diag([1., -1., -1., 1.]).tolist()))


class TableTest(unittest.TestCase):
    def test_offset_rectangle(self):
        obs = observation()
        obs["top"]["world_T_camera"][2][3] = 1.04
        table = estimate(obs)
        self.assertAlmostEqual(table["top_m"], .04)
        np.testing.assert_allclose(table["bounds_m"], [-.4, .5, -.3, .4], atol=.001)

    def test_clipped_and_occluded_edges_are_unknown(self):
        obs = observation()
        depth = np.full((100, 120), 3, dtype="<f4")
        depth[:80, 20:110] = 1
        depth[:80, :30] = .7
        obs["top"]["depth_m"] = raw(depth)
        table = estimate(obs)
        self.assertIsNone(table["bounds_m"][0])
        self.assertIsNone(table["bounds_m"][3])
        self.assertGreater(table["edge_votes"][1], 60)

    def test_missing_plane_fails_closed(self):
        obs = observation()
        obs["top"]["depth_m"] = raw(np.zeros((100, 120), "<f4"))
        with self.assertRaises(ValueError):
            estimate(obs)

    def test_reload_finite_support(self):
        import json
        from m51_table import table_geom

        frozen = json.loads(json.dumps(estimate(observation())))
        geom = table_geom(frozen)
        self.assertEqual(geom["type"], "box")
        np.testing.assert_allclose(geom["pos"][:2], [.05, .05])
        np.testing.assert_allclose(geom["size"][:2], [.45, .35])
        self.assertAlmostEqual(geom["pos"][2] + geom["size"][2], -1)

    def test_public_client(self):
        import io
        import json
        from m51_table import capture
        from target_client import TargetClient

        replies = io.StringIO('{"version":"m5.1"}\n' + json.dumps(observation()) + '\n')
        requests = io.StringIO()
        table = capture(TargetClient(replies, requests))
        self.assertEqual(table["frame"], 0)
        self.assertEqual([json.loads(s)["op"] for s in requests.getvalue().splitlines()],
                         ["capabilities", "sense"])

    def test_partial_edge_survives_majority_occlusion(self):
        obs = observation()
        depth = np.full((100, 120), 3, dtype="<f4")
        depth[5:95, 10:110] = 1
        depth[75:, :80] = .7
        obs["top"]["depth_m"] = raw(depth)
        self.assertAlmostEqual(estimate(obs)["bounds_m"][2], -.45)
