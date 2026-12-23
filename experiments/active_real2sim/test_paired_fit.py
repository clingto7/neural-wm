import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from gaussian_probe import projected_mask, separation
from paired_fit import export
from splat_loss import loss


class PairedTests(unittest.TestCase):
    def test_project_before_comparing(self):
        frame=dict(rgb=dict(shape=[20,20,3]),world_T_camera=np.eye(4),
                   K=[[10,0,10],[0,10,10],[0,0,1]])
        def mask(x,z=1.):
            return projected_mask(np.array([[x,0.,z]]),frame)
        self.assertEqual(separation([mask(0),mask(.5)]),1.)
        self.assertEqual(separation([mask(0),mask(.5),mask(.5)]),0.)
        for clipped in (mask(1.),mask(0.,-.1)):
            self.assertIsNone(separation([mask(0),clipped]))

    def test_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace=Path(tmp)/'trace'
            def row(event,**data):
                return json.dumps(dict(event=event,data=data))+'\n'
            lines=''
            for op in ['sense']+2*['sense','trajectory','trajectory','sense']:
                lines+=row('request',op=op)+row('reply',top='top',wrist='wrist')
            trace.write_text(lines)
            with self.assertRaises(ValueError):
                export(trace)
            trace.write_text(lines+row('request',op='end_exploration')+'invalid after boundary')
            with patch('paired_fit.reduce_segment',side_effect=lambda x:x):
                self.assertEqual(export(trace)['pair'],['top','wrist'])

    def test_l1_gradient_excludes_occlusion(self):
        image=torch.ones((2,1,2,5),requires_grad=True)
        obs=dict(valid=[True,False],foreground=[True,False],counts={},
                 eye=[0.,0.,1.],ray=[[0.,0.,-1.]]*2,depth=[1.,1.])
        with patch('splat_loss.observation',return_value=obs), \
             patch('splat_loss.render',return_value=image), \
             patch('splat_loss.decode_camera',return_value=(np.zeros((1,2,3)),None)):
            value,_,_=loss(dict(origin_m=[0.,0.,0.]),dict(frames=[{},{}]),
                           torch.eye(3),(1.,625.),rgb_only=True)
        self.assertAlmostEqual(value.item(),1/3)
        value.backward()
        self.assertTrue((image.grad[:,:,1]==0).all())
        self.assertTrue((image.grad[:,:,:,:3][:,:,0]>0).all())
