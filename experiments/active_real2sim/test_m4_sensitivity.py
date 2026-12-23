import unittest
import numpy as np
import torch

from m32 import initialize, snapshot
from m4_fit import matrices
from m4_sensitivity import Replay, KEYS
from m4_replay import motion


class Sensitivity(unittest.TestCase):
    def test_free_pose(self):
        q = torch.tensor([[.1,.2,.3,.5,.5,.5,.5]], requires_grad=True)
        a = matrices(q)
        torch.testing.assert_close(a[0,:,:3],torch.eye(3).roll(1,0))
        torch.testing.assert_close(a[0,:,3], q[0,:3])
        self.assertTrue(torch.autograd.grad(a[0,0,0],q)[0].isfinite().all())

    def test_controlled_contact(self):
        w = dict(version='m31-rgbd-2', origin_m=[0.,0.,0.],
                 boxes_m=[[-.05,-.04,0.,.05,.04,.04]])
        r = Replay(snapshot(w,initialize(w,mass=.22,opened=KEYS)))
        inputs = motion(np.linspace([-.0621,.015,.025],[-.0615,.015,.025],2),r.dt)
        J, poses = r.jac(r.initial, inputs)
        self.assertTrue(np.isfinite(J).all())
        np.testing.assert_allclose(poses, r.predict(r.initial,inputs), atol=1e-8)
        for i,k in enumerate(KEYS):
            h = np.eye(4)[i]*1e-7
            fd = (r.predict(r.initial+h,inputs)-r.predict(r.initial-h,inputs))/2e-7
            np.testing.assert_allclose(J[-1,:,i],fd[-1],atol=1e-6,rtol=.02,err_msg=k)
        self.assertGreater(abs(J[-1]).max(),1e-6)
