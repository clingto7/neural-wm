import unittest
import numpy as np
from mesh_asset import partition


class FootprintTest(unittest.TestCase):
    def test_generic_nonoverlapping_cover(self):
        for kind in range(3):
            mask = np.ones((48,64),np.uint8)
            if kind:
                mask[:32,16:48] = 0
            if kind==2:
                mask[:32,48:] = 0
            cover = np.zeros_like(mask)
            for x,y,w,h in partition(mask):
                cover[y:y+h,x:x+w] += 1
            np.testing.assert_array_equal(cover,mask)

    def test_empty(self):
        with self.assertRaises(ValueError):
            partition(np.zeros((40,40),np.uint8))

    def test_mesh_roundtrip_and_spread(self):
        from pathlib import Path
        import tempfile
        from geometry import MeshAsset, surface
        from second_push import disagreement
        v = np.array([[-.05,-.02,0.],[.05,-.02,0.],[0.,.04,.01]])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder/"asset.npz",vertices=v,faces=[[0,1,2]],
                     boxes=[[0.,0.,.05,.03]],height=.02)
            obj = MeshAsset.load(folder)
            np.testing.assert_array_equal(surface(obj)[0],v)
            q = np.zeros((2,1,7))
            q[:,:,3] = 1
            q[1,:,0] = .01
            self.assertAlmostEqual(disagreement(q,obj),5.)
            np.testing.assert_array_equal(obj.vertices,v)

    def test_pipeline_order(self):
        from pathlib import Path
        import tempfile
        from mesh_pipeline import pipeline
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = []
            def record(cmd,**kwargs):
                self.assertTrue(kwargs["check"])
                jobs.append(cmd)
            pipeline(root,root/"result",weights=root,run=record)
            self.assertEqual(Path(jobs[0][2]).name,"rgbd_capture.py")
            self.assertEqual([cmd[3] for cmd in jobs[1:]],[
                "sam","shape","sam","shape","build","plan","execute","summary","feedback"])
            jobs.clear()
            pipeline(root,root/"result",raw=root,run=record)
            self.assertEqual([cmd[3] for cmd in jobs],["build","plan","execute","summary","feedback"])
