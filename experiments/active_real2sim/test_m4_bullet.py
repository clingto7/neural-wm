import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from importlib.util import find_spec

import mujoco as mj
import numpy as np

from m4_bullet import BulletPlant, without_pairs


@unittest.skipUnless(os.getenv('M4_PANDA') and find_spec('pybullet'), "requires Panda and Bullet")
class CrossTest(unittest.TestCase):
    def test_alignment(self):
        from scene import model
        from vip_scan import rig
        from vip_push import BLOCK
        def configure(xml):
            return rig(xml,Path(os.environ['M4_PANDA']),"bottom",False)
        native = model(.3,shape=BLOCK,configure=configure)
        m = model(.3,shape=BLOCK,configure=lambda x:without_pairs(configure(x)))
        self.assertEqual((native.npair,m.npair),(4,0))
        for name in ('geom_size','geom_pos','body_mass','body_inertia','cam_pos','cam_quat'):
            np.testing.assert_array_equal(getattr(m,name),getattr(native,name))
        d = mj.MjData(m)
        d.qpos[7:9] = [.03,.01]
        d.qpos[10:14] = [np.cos(.2),0,0,np.sin(.2)]
        mj.mj_forward(m,d)
        start = d.qpos[7:].copy()
        plant = BulletPlant(SimpleNamespace(model=m,data=d),.3)
        self.addCleanup(plant.close)
        plant.reset()
        pos,_ = plant.call(plant.p.getBasePositionAndOrientation, plant.obj)
        np.testing.assert_allclose(pos,d.body('object').xipos,atol=1e-8)
        for _ in range(50):
            plant.step(np.zeros(7))
        np.testing.assert_allclose(d.qpos[7:],start,atol=2e-4)
        self.assertTrue(plant.call(plant.p.getContactPoints,plant.obj))
        self.assertFalse(plant.touching)
