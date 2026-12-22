import unittest

import numpy as np
from target_client import decode_camera


class FrameDecoder(unittest.TestCase):
    def test_lossless_arrays_and_truncated_frame(self):
        frame = {"rgb": {"dtype": "|u1", "shape": [1, 1, 3], "data": "AQID"},
                 "depth_m": {"dtype": "<f4", "shape": [1, 1], "data": "AACAPw=="}}
        rgb, depth = decode_camera(frame)
        np.testing.assert_array_equal(rgb, [[[1, 2, 3]]])
        np.testing.assert_array_equal(depth, [[1.]])
        frame["depth_m"]["data"] = "AQID"
        with self.assertRaises(ValueError):
            decode_camera(frame)
