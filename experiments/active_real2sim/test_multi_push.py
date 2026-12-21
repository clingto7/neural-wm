import unittest
import numpy as np
from geometry import surface, bar_x
from multi_push import SHAPES, SIDES, stroke, probe, PROBES, BANK, validate


class MultiPushTest(unittest.TestCase):
    def test_surface_matches_boxes(self):
        for shape in SHAPES:
            v,f = surface(shape)
            a,b,c = v[f].transpose(1,0,2)
            area = np.cross(b-a,c-a)[:,2]/2
            self.assertTrue((area>0).all())
            self.assertAlmostEqual(area.sum(),.0112)
            center = np.average((a+b+c)/3,axis=0,weights=area)
            np.testing.assert_allclose(center,[bar_x(shape)*16/28,.72/28,.02],atol=1e-10)

    def test_strokes(self):
        for j in range(len(PROBES)):
            start,a = probe(j)
            self.assertAlmostEqual(np.linalg.norm(np.subtract(start,a[:2])),.19)
        self.assertEqual(len({stroke(s,a) for s in SIDES for a in BANK}),126)
        with self.assertRaises(ValueError):
            validate([])
