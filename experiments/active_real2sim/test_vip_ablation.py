import unittest
import numpy as np
from vip_ablation import fit_t


class ScanTest(unittest.TestCase):
    def test_non_nominal_t(self):
        x,y = np.mgrid[-90:91,-110:111]
        keep = (abs(x)<=20)|(y>=50)
        g = fit_t(np.column_stack([x[keep],y[keep]])/1000,.034)
        np.testing.assert_allclose([g.width,g.length,g.stem,g.bar,g.height],
                                   [.18,.22,.04,.06,.034],atol=.001)
