import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from m32 import initialize, snapshot
from m33 import load_clip
from m4_replay import model, motion, native, planar, simulate
from test_m33 import sweep


class Replay(unittest.TestCase):
    def test_gap_and_invalid_measurements(self):
        rows = sweep()
        rows[1]['samples']['encoder'].pop(2)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'capture'
            path.write_text('\n'.join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, '100 Hz'):
                load_clip(path)
        with self.assertRaises(ValueError):
            motion([[0.,0.,0.], [np.nan,1.,2.]], .002)
        with self.assertRaises(ValueError):
            motion(np.zeros((2,3)), .003)

    def test_no_contact_and_offset_push(self):
        w = dict(version='m31-rgbd-2', origin_m=[0.,0.,0.],
                 boxes_m=[[-.05,-.04,0.,.05,.04,.04]])
        m = model(snapshot(w, initialize(w, mass=.22, opened=[])))
        for height in (.15, .026):
            tcp = np.linspace([-.08,.02,height], [-.02,.02,height], 41)
            path = motion(tcp, m.opt.timestep)
            np.testing.assert_allclose(path[:,0,:3], tcp[:-1])
            np.testing.assert_allclose(path[:,:,3], .15)
            q = planar(simulate(m, path))
            self.assertEqual(len(q), len(tcp))
            # Regression envelope for this 40 mm push, not a sensor error bound.
            ref = planar(native(m, path))
            np.testing.assert_allclose(q[:, :2], ref[:, :2], atol=.002)
            np.testing.assert_allclose(q[:, 2], ref[:, 2], atol=np.deg2rad(2))
            if height > .1:
                np.testing.assert_allclose(q, 0, atol=1e-7)
            else:
                self.assertGreater(q[-1,0], .01)
                self.assertLess(q[-1,2], -.01)
