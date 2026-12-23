import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from m4_distill import package
from m4_student import decide


class ImitationTest(unittest.TestCase):
    def test_conflict_and_stop(self):
        stop = [0.,-1.5,1,0.,0.,0.]
        forward = [0.,0.,0,.1,.2,.3]
        rows = [stop]*6 + [forward]*6
        self.assertIsNone(decide(rows,[0,-1.45]))
        np.testing.assert_allclose(decide(rows,[0,-.1]), [.1,.2,.3])

    def test_no_privileged_inputs(self):
        rows = [[0.,0.,0,.1,.2,.3]]
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)/"policy"
            package(out,[[-.03,-.12,0,.03,.02,.04]],rows)
            with zipfile.ZipFile(out/"actor.zip") as z:
                self.assertEqual(set(z.namelist()), {"weights","world","policy.py","policy.json",
                                                      "m4_stroke.py","target_client.py","m4_rgb_actor.py"})
                self.assertEqual(json.loads(z.read("weights")),rows)
