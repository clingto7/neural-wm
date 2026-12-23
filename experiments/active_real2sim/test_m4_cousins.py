from contextlib import closing
from pathlib import Path
import tempfile
import unittest

import numpy as np

from m32 import initialize, snapshot, update
from m4_world import export
from m4_cousins import Cousins, MODES
from test_m4_world import PANDA


@unittest.skipUnless(PANDA.is_file(), "provide M4_PANDA")
class CohortTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"world"
        world = dict(version="m31-rgbd-2", origin_m=[0.,0.,0.],
                     boxes_m=[[-.05,-.08,0.,.05,.08,.04]])
        self.belief = initialize(world,mass=.2,opened=["com_x","table_friction"])
        export(snapshot(world,self.belief), PANDA, self.path)
        self.extra = update(self.belief,dict(com_x=.015,table_friction=.3))

    def test_paired_modes(self):
        baseline = None
        for mode in MODES:
            with closing(Cousins(self.path, 3, mode, [self.extra], horizon=3)) as c:
                if baseline is None:
                    baseline = c.goals.copy()
                np.testing.assert_array_equal(baseline, c.goals)
                for i,meta in enumerate(c.metadata):
                    v = meta["values"]
                    self.assertAlmostEqual(c.models[i].body("estimate").ipos[0], v["com_x"])
                    self.assertAlmostEqual(c.models[i].pair_friction[0,0], v["table_friction"])
                state, done = c.act(c.states[:,1:8], ticks=5)
                self.assertTrue(done.all())
                np.testing.assert_allclose(state[:,0], .003)
                c.reset([0])
                self.assertEqual(list(c.done),[False,True,True])
                new,_ = c.step(np.zeros((3,1,20)))
                np.testing.assert_array_equal(state[1:],new[1:])
                self.assertAlmostEqual(new[0,0],.001)

    def test_seed_and_validation(self):
        with self.assertRaises(ValueError):
            Cousins(self.path, 2, "multiple")
        invalid = dict(self.extra,values=dict(self.extra["values"],Ixx=-1.))
        with self.assertRaises(ValueError):
            Cousins(self.path, 2, "combined", [invalid])
        def sequence():
            with closing(Cousins(self.path, 2, "combined", [self.extra],task="region")) as c:
                data = []
                for _ in range(10):
                    c.reset()
                    self.assertTrue(np.all(c.goals[:,2] == 0.))
                    data.extend(c.metadata)
                return data
        sample = sequence()
        self.assertEqual({e["hypothesis"] for e in sample},{0,1})
        self.assertEqual(sequence(), sample)
