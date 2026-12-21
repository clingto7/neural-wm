import unittest
from collections import Counter
import numpy as np
from geometry import solid
from rgbd_solid import recover, closed_mesh


class ReconstructionTest(unittest.TestCase):
    def test_closed_and_metric(self):
        for shape in ("T","L"):
            g = solid(shape)
            v,faces = closed_mesh(g)
            edges = Counter((a,b) for t in faces for a,b in zip(t,np.roll(t,-1)))
            for (a,b),count in edges.items():
                self.assertEqual((count,edges[b,a]),(1,1))
            a,b,c = v[faces].transpose(1,0,2)
            volume = (a*np.cross(b,c)).sum()/6
            self.assertAlmostEqual(volume,g.height*(g.width*g.bar+g.stem*(g.length-g.bar)))

    def test_nonstandard_dimensions(self):
        y,x = np.mgrid[:240,:240]
        x,y = x-120,120-y
        mask = ((abs(x-12)<16)&(abs(y+6)<71))|((abs(x-32)<66)&(y>=35)&(y<=64))
        data = dict(rgb=np.stack([mask[...,None]*np.array([200,10,10])]*2),
                    depth=np.ones((2,240,240)),k=np.array([[1000,0,120],[0,1000,120],[0,0,1]]),
                    eye=np.array([[0,0,1.032]]*2),camera=np.stack([np.diag([1,-1,-1])]*2))
        g,pose,n = recover(data)
        np.testing.assert_allclose([g.width,g.length,g.stem,g.bar,g.offset,g.height],
                                   [.130,.140,.030,.029,.020,.032],atol=.001)
        np.testing.assert_allclose(pose[:3],[.0125,-.0065,.016],atol=.001)
        self.assertEqual(len(n),2)
