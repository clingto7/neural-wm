import unittest
import numpy as np
from vip_loop import scenes, pose7, waypoints, READY, cost, planar, PROBE


class LoopTest(unittest.TestCase):
    def test_pairs(self):
        self.assertEqual(list(scenes()),list(scenes()))
        for (x,y),mu,initial,goal in scenes():
            self.assertTrue((abs(x)<=.085 and .065<=y<=.085) or
                            (abs(x)<=.010 and -.085<=y<=.035))
            p = pose7(initial)
            np.testing.assert_allclose(planar(p), np.array(initial)*[1000,1000,1])
            self.assertGreater(cost(planar(p),goal),0)
            for a in PROBE:
                w = waypoints(p,a)
                np.testing.assert_allclose(w[[0,-1]],[READY,READY])
                self.assertAlmostEqual(np.linalg.norm(w[3]-w[2]),.055)

    def test_stop_preferred_over_overshoot(self):
        self.assertLess(cost([0,111,0],[0,120,0]),cost([0,175,0],[0,120,0]))

    def test_goal_overlap(self):
        from vip_audit import overlap
        goal = [12.,-8.,45.]
        np.testing.assert_allclose(overlap(goal,goal),[1,1])
        np.testing.assert_allclose(overlap(goal,[400.,0.,0.]),[0,0])
