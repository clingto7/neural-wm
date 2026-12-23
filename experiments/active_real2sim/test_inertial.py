import unittest
import numpy as np
import test_m33


class Gradients(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)
        from m32 import initialize
        self.world=dict(version='m31-rgbd-2',boxes_m=[[-.05,-.04,0,.03,.05,.04]],origin_m=[0.,0.,0.])
        self.b=initialize(self.world,mass=.2,opened=['mass','Izz','tool_restitution'])
        self.clip=test_m33.PublicSweep().clip()

    def test_inertia_visual_gradient(self):
        from m33 import clip_loss
        import torch
        def objective(v):
            return clip_loss(self.world,self.clip,v,solver='impulse',weights=(1.,625.))[0]
        self.clip['tcp'][:,0]-=.018
        self.clip['tcp'][:,1]+=np.arange(21)*.0004
        v=dict(self.b['values'],tool_restitution=.15)
        for k in ('mass','Izz','tool_restitution','com_x','com_y','table_friction','tool_friction'):
            x=torch.tensor(v[k],dtype=torch.float64,requires_grad=True)
            g,=torch.autograd.grad(objective(dict(v,**{k:x})),x)
            h=1e-6*max(abs(v[k]),1e-3)
            fd=(objective(dict(v,**{k:v[k]+h}))-objective(dict(v,**{k:v[k]-h})))/(2*h)
            self.assertGreater(abs(float(g)),1e-9,k)
            self.assertAlmostEqual(float(g),float(fd),delta=max(1e-7,abs(float(fd))*.01),msg=k)

    def test_multi_step_and_stationary(self):
        from visual_refine import fit
        b,_,info=fit(self.world,self.b,self.clip,steps=3)
        scores=[p["objective"] for p in info["history"]]
        self.assertGreater(len(scores),1)
        self.assertEqual(min(scores),scores[info["selected_step"]])
        lifted=test_m33.PublicSweep().clip(.25)
        b,_,info=fit(self.world,self.b,lifted,steps=3)
        self.assertEqual(b,self.b)

    def test_live_dispatch(self):
        from m34 import calibrate
        from m32 import snapshot
        from test_m33 import sweep
        import json
        lines = [json.dumps(row)+'\n' for row in sweep()]
        cfg=dict(steps=2,solver="impulse",renderer="soft")
        model,end,info=calibrate(snapshot(self.world,self.b),np.eye(3),lines,refinement=cfg)
        self.assertTrue(np.isfinite(end).all())
        self.assertLessEqual(info["selected_loss"],info["before_loss"])
        self.assertEqual(info["fit"]["solver"],"impulse")
