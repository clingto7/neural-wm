import unittest
from unittest.mock import patch
import numpy as np
from m34 import stitch
from public_asset import samples
from visual_push import measure,split,finish


class JointTests(unittest.TestCase):
    def test_continuous(self):
        def clip(start):
            return dict(times=np.array([start,start+.1]),tcp=np.zeros((11,3)),
                        frames=[start,start+.1],indices=np.array([0,10]),frame_ids=np.array([0,1]))
        c=stitch(clip(0),clip(.1))
        self.assertEqual(len(c["tcp"]),21)
        self.assertEqual(c['frames'],[0,.1,.2])
        self.assertEqual(c['frame_ids'].tolist(),[0,1,2])
        self.assertEqual(c['indices'].tolist(),[0,10,20])
        with self.assertRaises(ValueError):
            stitch(clip(0),clip(.11))
        broken=clip(.1)
        broken['tcp'][0,0]=.01
        with self.assertRaises(ValueError):
            stitch(clip(0),broken)

    def test_surface(self):
        rgb=np.zeros((8,8,3),dtype=np.uint8)
        d=np.ones((8,8))
        d[1:6,1:6]=.96
        frame=dict(K=np.diag([100,100,1]),world_T_camera=np.diag([1,-1,-1,1]))
        frame['world_T_camera'][2,3]=1
        w=dict(origin_m=[.03,-.03,0],boxes_m=[[-.025,-.025,0,.025,.025,.04]])
        with patch('public_asset.decode_camera',return_value=(rgb,d)):
            _,mask,xyz=samples(frame,w)
        self.assertEqual(mask.sum(),25)
        np.testing.assert_allclose(xyz[:,2],.04)
        self.assertLess(abs(xyz[:,:2]).max(),.025)

    def test_bounded_correction(self):
        with patch('visual_push.decode_camera',return_value=(np.zeros((20,20,3)),None)):
            with self.assertRaises(ValueError):
                measure({}, {})
        p=dict(heading=0.,goal=[.2,.1],selected=dict(start=[0,-.18],end=[.01,.01]))
        with patch('visual_push.measure',return_value=(np.zeros(2),-.1)):
            action,_=finish(p,{},dict(boxes_m=[[0,-.12]]))
        self.assertLessEqual(np.max(abs(np.array(action['waypoints'][0]['target'][:2])-[.01,.01])),.015001)
        self.assertEqual(len(split(p)),2)
