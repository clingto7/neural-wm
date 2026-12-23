import base64
import unittest

import numpy as np

from m32 import snapshot, initialize
from m4_mpc import locate, plan, rotation, lateral
from m4_replay import model
from test_m4_tasks import END, DEPLOY, run


class MpcTest(unittest.TestCase):
    boxes = np.array([[-.025,-.1,0.,.025,.05,.04],[-.1,.05,0.,.1,.1,.04]])

    def test_occluded_goal(self):
        y,x = np.indices((160,160))
        points = np.column_stack((x.ravel()-80,80-y.ravel()))*.004
        yaw = .24
        u,v = ((points-[.02,.12])@rotation(yaw)).T
        mask = (abs(u)<.1)&(v>.05)&(v<.1)
        rgb = np.zeros((160*160,3),dtype='u1')
        rgb[mask] = [0,210,210]
        frame = dict(rgb=dict(data=base64.b64encode(rgb), shape=[160,160,3]),
                     world_T_camera=[[1,0,0,0],[0,-1,0,0],[0,0,-1,1],[0,0,0,1]],
                     K=[[250,0,80],[0,250,80],[0,0,1]])
        pose = locate(frame,self.boxes,True)
        np.testing.assert_allclose(pose[:2],[.02,.12],atol=.005)
        self.assertAlmostEqual(pose[2],yaw,delta=.035)
        with self.assertRaises(ValueError):
            locate(frame,self.boxes)

    def test_receding_segment(self):
        w = dict(version="m31-rgbd-2", origin_m=[0.,0.,0.],boxes_m=self.boxes.tolist())
        m = model(snapshot(w,initialize(w,mass=.22,opened=[])))
        start,goal = np.zeros(3), np.array([0.,.11,.05])
        short, first = plan(m,self.boxes,start,goal,.56)
        full, _ = plan(m,self.boxes,start,goal,1.)
        self.assertLess(short["waypoints"][2]["steps"],full["waypoints"][2]["steps"])
        self.assertEqual(first["selected"],int(np.argmin([r["cost_m"] for r in first["options"]])))
        self.assertGreater(short["waypoints"][-1]["target"][2],.1)
        with self.assertRaises(ValueError):
            plan(m,self.boxes,goal,start,1.)

    def test_lateral_approach_and_retraction(self):
        w = dict(version="m31-rgbd-2", origin_m=[0.,0.,0.],boxes_m=self.boxes.tolist())
        m = model(snapshot(w,initialize(w,mass=.22,opened=[])))
        for dx in (-.03,.03):
            command,info = lateral(m,self.boxes,np.zeros(3),np.array([dx,.12,0.]))
            points = command["waypoints"]
            self.assertGreater((points[2]["target"][0]-points[1]["target"][0])*dx,0.)
            self.assertTrue(info["lateral"])
            self.assertGreater(points[3]["target"][2],.1)

    def test_latest_only_returns_public_samples(self):
        replies,events = run([END,DEPLOY,dict(op="trajectory",latest=True)])
        self.assertEqual(set(replies[-1]), {"ok","samples"})
        self.assertTrue(all(len(v)<=1 for v in replies[-1]["samples"].values()))
        self.assertEqual(events[-1]["event"],"trajectory_end")
