import unittest
import numpy as np
from push_task import BANK, REFERENCE, error, planar, select, validate, models
from exploration import ACTIONS, HELD
from stability import DENSE


class TaskTest(unittest.TestCase):
    def test_units_and_wrapping(self):
        p = planar([.003,-.004,0,0,0,0,1])
        np.testing.assert_allclose(error(p,[0,0,-179]),[5,1])

    def test_disjoint_and_selection(self):
        self.assertEqual(len(set(BANK)),42)
        self.assertFalse(set(BANK).intersection(REFERENCE+ACTIONS+HELD))
        poses = np.zeros((42,3))
        poses[8] = [20,10,358]
        self.assertEqual(select(poses,[20,10,-2]),8)
        with self.assertRaises(ValueError):
            validate([])

    def test_fixed_branch(self):
        def path(mode,last):
            return dict(mode=mode,steps=[dict(action=a,winner=last) for a in (0,1,2)])
        _,fixed,active = models([path("active",4),path("uniform",5)])
        np.testing.assert_equal(fixed,DENSE[5])
        np.testing.assert_equal(active,DENSE[4])
