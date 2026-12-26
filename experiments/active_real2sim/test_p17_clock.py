import json
import os
from pathlib import Path
import unittest

import numpy as np

from p17_clock import receipt, visible, world_points
from p17_clock_check import score


class Clock(unittest.TestCase):
    def test_delivery_before_decision_and_one_sided_velocity(self):
        rows = [dict(frame=0, encoder=dict(time_s=0)),
                dict(frame=110, top=dict(time_s=.1), encoder=dict(time_s=.11)),
                dict(frame=90, received_ms=120, encoder=dict(time_s=.09))]
        self.assertNotIn("top", visible(rows, 100))
        self.assertEqual(visible(rows, 110, exposure_ms=100)["encoder"]["sample_ms"], 0)
        self.assertEqual(visible(rows[::-1], 120, exposure_ms=100)["encoder"]["sample_ms"], 90)
        self.assertEqual(visible(rows[::-1], 120), visible(rows, 120))
        self.assertEqual(visible(rows, 120)["encoder"]["sample_ms"], 110)

    def test_future_and_malformed(self):
        for t in (.111, .1092, -.001):
            with self.assertRaises(ValueError):
                visible([dict(frame=110, top=dict(time_s=t))], 110)
        with self.assertRaises(ValueError):
            visible([dict(frame=110, top=dict(time_s=.1, value=x)) for x in (0, 1)], 110)

    def test_command(self):
        cmd = dict(before=1, received_ms=4, reply=dict(ok=True, frame=2, through=90),
                   request=dict(points=[dict(frame=90)]))
        self.assertIsNone(receipt(cmd, 3))
        self.assertEqual(receipt(cmd, 4)["accepted_ms"], 2)
        cmd["reply"]["through"] = 91
        with self.assertRaises(ValueError):
            receipt(cmd, 4)

    def test_axes_and_units(self):
        t = np.diag([1., -1, -1, 1])
        t[:3, 3] = [.1, .2, .8]
        cam = dict(K=[[100, 0, 80], [0, 100, 80], [0, 0, 1]], world_T_camera=t)
        np.testing.assert_allclose(world_points(cam, [[80.5, 81.5]], [.6]), [[.103, .191, .2]])
        t[0, 0] = -1
        with self.assertRaises(ValueError):
            world_points(cam, [[80, 80]], [.6])

    @unittest.skipUnless(os.getenv("P17_PUBLIC"), "requires A1 capture")
    def test_real_faults(self):
        data = json.loads(Path(os.environ["P17_PUBLIC"]).read_bytes())
        panda = os.environ["M4_PANDA"]
        score(data, panda)
        for key, field, msg in (("top", "world_T_camera", "top mount"),
                                ("wrist", "world_T_camera", "wrist mount"),
                                ("encoder", "world_T_tcp", "encoder FK")):
            matrix = data["rows"][2][key][field]
            old = matrix[0][3]
            matrix[0][3] += .02
            with self.assertRaisesRegex(ValueError, msg+" at 210"):
                score(data, panda)
            matrix[0][3] = old
        data["rows"][1]["top"]["time_s"] = .111
        with self.assertRaisesRegex(ValueError, "future sample"):
            score(data, panda)
