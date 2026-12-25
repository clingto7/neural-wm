import unittest

import m51_views as views


class Views(unittest.TestCase):
    def test_delayed_wrist_joins_exposure_not_delivery(self):
        def sample(t):
            return {"time_s": t}

        rows = [
            dict(frame=0, top=sample(.001), wrist=sample(-.002), encoder=sample(.002)),
            dict(frame=110, top=sample(.101), wrist=sample(-.002), encoder=sample(.102)),
            dict(frame=150, top=sample(.101), wrist=sample(.098), encoder=sample(.142)),
            dict(frame=210, top=sample(.201), wrist=sample(.098), encoder=sample(.202)),
        ]
        aligned = views.align(rows)
        self.assertEqual([r["frame"] for r in aligned], [0, 100, 200])
        self.assertEqual(aligned[1]["indices"], dict(top=1, wrist=2, encoder=1))
        self.assertEqual(aligned[1]["age_ms"]["wrist"], 50)
        self.assertIsNone(aligned[2]["indices"]["wrist"])

    def test_rejected_motion_keeps_original_reply_and_costs_no_planned_ticks(self):
        import io
        import json
        from target_client import TargetClient

        start = dict(frame=0, encoder=dict(time_s=0, joint_rad=[0]*7),
                     wrist=dict(time_s=0), top=dict(time_s=0))
        replies = [dict(version="m5.1"), start, dict(ok=False, error="invalid"), start]
        client = TargetClient(io.StringIO("".join(json.dumps(r)+"\n" for r in replies)),
                              io.StringIO())
        log = views.capture(client, [(100, [1]*7)])
        self.assertEqual(log["actions"][0]["reply"], replies[2])
        self.assertEqual(log["interaction_s"], 0)
        self.assertEqual(log["rows"], [start, start])

    def test_coverage_counts_unique_consistent_top_pixels(self):
        import numpy as np
        from m22_sensors import raw

        def camera(depth):
            return dict(time_s=0, K=np.eye(3).tolist(), world_T_camera=np.eye(4).tolist(),
                        rgb=raw(np.zeros((1, 3, 3), "u1")),
                        depth_m=raw(np.array([depth], "<f4")))

        rows = [dict(frame=0, encoder=dict(time_s=0), top=camera([.5]*3),
                     wrist=camera([.502, .55, 0]))]
        metrics = views.compare(rows)
        self.assertEqual(metrics["covered_px"], 1)
        self.assertEqual(metrics["over_10mm"], 1)
        self.assertAlmostEqual(metrics["coverage"], 1/3)
        self.assertAlmostEqual(metrics["mae_mm"], 26, places=3)

    def test_replay_reports_real_camera_travel_and_missing_pairs(self):
        import numpy as np
        from m22_sensors import raw

        pose = np.eye(4)
        cam = dict(time_s=0, world_T_camera=pose.tolist(), K=np.eye(3).tolist(),
                   rgb=raw(np.zeros((1, 1, 3), "u1")), depth_m=raw(np.ones((1, 1), "<f4")))
        pose[0, 3] = .03
        rows = [dict(frame=0, encoder=dict(time_s=0), wrist=cam, top=cam),
                dict(frame=110, encoder=dict(time_s=.1), top=cam,
                     wrist=dict(cam, time_s=.1, world_T_camera=pose.tolist()))]
        metrics = views.compare(rows)
        self.assertEqual(metrics["pairs"], 1)
        self.assertAlmostEqual(metrics["wrist_path_m"], .03)
