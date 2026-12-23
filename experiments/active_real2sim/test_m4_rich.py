import unittest

import numpy as np

from m4_rich import grid
from m4_rich_coverage import witness


class RichActions(unittest.TestCase):
    def test_grid(self):
        actions = grid()
        self.assertEqual(np.unique(actions,axis=0).shape,(100,3))
        self.assertLessEqual(np.abs(actions).max(),1.)
        self.assertTrue(np.allclose(actions[:,0]+actions[:,1],
                                    np.tile(np.repeat([-.16,-.08,0,.08,.16],4),5)))

    def test_feasible_beats_higher_reward(self):
        def row(x, yaw):
            return dict(ok=True,reward=-((x/.05)**2+(yaw/.35)**2),goal=[0]*3,
                        final=[x,0,yaw])
        choices = [row(.031,0),row(.029,.24),row(.029,.25)]
        self.assertIs(witness(choices),choices[1])
        self.assertIs(witness([choices[0],row(.04,.3)]),choices[0])
