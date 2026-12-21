from pathlib import Path
import tempfile
import unittest
import numpy as np
from vip_client import observe, publish, submit
from vip_suite import relative, residual, scenario, values, rank


class SuiteTest(unittest.TestCase):
    def test_local_goal_composition(self):
        p,q,g = [17,-15,175],[23,-20,-155],[5,40,178]
        np.testing.assert_allclose(residual(relative(p,g),relative(p,q)),relative(q,g))

    def test_two_step_detour(self):
        # One push must initially increase error to solve the goal in two.
        delta = np.array([[3.,0,0],[-2.,0,0]])
        x = np.array([1.,0,0])
        V = values(delta)
        self.assertEqual(rank(x,delta,V,1),[])
        self.assertEqual(set(rank(x,delta,V,2)),{0,1})
        self.assertEqual(rank(np.zeros(3),delta,V,3),[])

    def test_mailbox(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(observe(root),{"pending":0})
            packet = dict(step=0,options=[[10,0,0,0,0,0,0]])
            publish(root/"obs-0.json",packet)
            self.assertEqual(observe(root),packet)
            with self.assertRaises(ValueError):
                submit(root,0,4)
            submit(root,0,10)
            with self.assertRaises(FileExistsError):
                submit(root,0,-1)
            self.assertEqual(observe(root),{"pending":1})
            publish(root/"done.json",{"done":True})
            self.assertEqual(observe(root),{"done":True})

    def test_settings(self):
        self.assertEqual(len({scenario(i)[0] for i in range(3)}),3)

    def test_scan_tracking_under_partial_occlusion(self):
        from types import SimpleNamespace
        from vip_tracker import template, locate
        from vip_loop import planar
        x,y = np.mgrid[-100:101,-100:101]
        t = (abs(x)<25)|(y>50)
        points = np.column_stack((x[t],y[t],np.full(t.sum(),40)))/1000
        ref = template([points],.04)
        rgb = np.zeros((1,256,256,3),np.uint8)
        v,u = np.mgrid[:256,:256]
        # Project a translated T at 2 mm per pixel and hide part of its stem.
        a,b = (u-128)*2-12,(128-v)*2+14
        visible = (abs(a)<100)&(abs(b)<100)&((abs(a)<25)|(b>50))&(b>-65)
        rgb[0,visible,0] = 255
        cam = np.diag([1.,-1.,-1.,1.])
        cam[2,3] = .64
        K = np.array([[300,0,128.5],[0,300,128.5],[0,0,1.]])
        obs = SimpleNamespace(rgb=rgb,K=K,camera_to_world=cam)
        np.testing.assert_allclose(planar(locate(obs,.04,ref)),[12,-14,0],atol=2)
