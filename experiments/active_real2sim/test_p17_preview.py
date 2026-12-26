import os
import unittest

import numpy as np

from m51_replay import motion
from p17_preview import preview
from p17_preview_check import compare
from p17_window import calibrate, digest
from p17_window_check import load


@unittest.skipUnless(os.getenv("P17_CONTINUOUS"), "requires public continuous dev capture")
class Preview(unittest.TestCase):
    def test_future_encoder_changes_only_conditional_path(self):
        data, video, path = load(os.environ["P17_CONTINUOUS"])
        saved, rows = data["saved"], data["rows"]
        panda = os.environ["M4_PANDA"]
        start = calibrate(saved["world"], rows+video, 1500, received=1500)
        first = preview(saved, start, data["actions"][1:2], panda)
        original = compare(saved, start, 2800, first, path, video, rows)
        for row in rows:
            if 2000 <= row["frame"] <= 2800:
                row["encoder"]["joint_rad"][0] += .04
        changed = calibrate(saved["world"], rows+video, 1500, received=1500)
        second = preview(saved, changed, data["actions"][1:2], panda)
        self.assertEqual(digest(first), digest(second))
        result = compare(saved, changed, 2800, second, motion(rows, panda), video, rows)
        self.assertGreater(result["joint_rms_rad"], original["joint_rms_rad"]+.005)
        self.assertGreater(np.linalg.norm(np.subtract(result["replay_final"][:3],
                                                     original["replay_final"][:3])), .001)
        self.assertEqual(original["command_final"], result["command_final"])
        self.assertEqual(len(result["visible_iou_command_replay"]), 13)
