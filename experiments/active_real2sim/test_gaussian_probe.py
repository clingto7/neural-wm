import unittest
from unittest.mock import patch
import math
import numpy as np
import torch

from gaussian_probe import dispersion,select
from gaussian_eval import held
from m34 import digest,motions


class ProbeTest(unittest.TestCase):
    def test_motion_rms(self):
        points=torch.tensor([[1.,0.],[-1.,0.]])
        state=(torch.zeros(2,2),torch.zeros(2))
        shift=(torch.tensor([[0.,0.],[3.,4.]]),state[1])
        turn=(state[0],torch.tensor([math.pi,math.pi]))
        self.assertAlmostEqual(dispersion([state,state],points)[0],0.)
        self.assertAlmostEqual(dispersion([state,shift],points)[0],5/math.sqrt(2),places=5)
        self.assertAlmostEqual(dispersion([state,turn],points)[0],2.,places=5)

    def test_start_disagreement_does_not_create_gain(self):
        cloud=[[0.,0.,.04,100,150,30]]
        world=dict(visual_sha256=digest(cloud),origin_m=[0.,0.,0.],
                   boxes_m=[[-.03,-.03,0.,.03,.03,.04]])
        m=dict(world=world,belief=dict(values={}))
        poses=[np.eye(3),np.eye(3)]
        poses[0][0,2]=.04
        def static(boxes,start,tcp,values):
            return [(start[:2],start[2])]*len(tcp)
        with patch('gaussian_probe.rollout',side_effect=static):
            result=select([m,m],poses,cloud)
        self.assertEqual(result['winner'],0)
        self.assertEqual(result['origin_m'],[.02,0.])
        for row in result['candidates']:
            self.assertEqual(row['score_m'],0.)
            self.assertLessEqual(max(map(abs,row['xy'])),.09)
            cmd=motions(True,row['xy'])
            self.assertEqual(sum(w['steps'] for c in cmd for w in c['waypoints']),7800)
        with self.assertRaises(ValueError):
            select([m,m],poses,[[.01,0.,0.]])

    def test_holdout_symmetry(self):
        a,b=held('left'),held('right')
        self.assertEqual(a[0],b[0])
        for j in (1,2):
            for x,y in zip(a[j]['waypoints'],b[j]['waypoints']):
                self.assertEqual(x['target'][0],-y['target'][0])
                self.assertEqual(x['target'][1:],y['target'][1:])
                self.assertEqual(x['steps'],y['steps'])

    def test_isolated_no_foreground(self):
        from m34 import visible_clip
        clip=dict(tcp=np.zeros((41,3)),frames=list('abcde'),times=np.arange(5)/10,
                  indices=np.arange(5)*10,frame_ids=np.arange(5))
        out=visible_clip(clip,[2])
        self.assertIs(out['tcp'],clip['tcp'])
        self.assertEqual(out['frames'],list('abde'))
        self.assertEqual(out['indices'].tolist(),[0,10,30,40])
        for bad in ([0],[4],[1,2]):
            with self.assertRaises(ValueError):
                visible_clip(clip,bad)
