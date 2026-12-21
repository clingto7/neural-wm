import unittest
import numpy as np
from vip_live import actions, relative, train
from vip_loop import pose7, waypoints, READY


class LiveTest(unittest.TestCase):
    def test_sides(self):
        bank = actions([.035,.055,.085,.115])
        self.assertEqual(len(set(bank)),48)
        self.assertEqual(len(set(a[2:] for a in actions([.055]))),4)
        for action in bank:
            w = waypoints(pose7([0,0,90]),action)
            np.testing.assert_allclose(w[[0,-1]],[READY,READY])
            x,y,u,v = action
            np.testing.assert_allclose(w[2,:2],[-y,x],atol=1e-10)
            np.testing.assert_allclose((w[3]-w[2])[:2],[-v,u],atol=1e-10)

    def test_relative_frame(self):
        a = relative([0,0,0],[35,10,3])
        b = relative([10,20,90],[0,55,93])
        np.testing.assert_allclose(a,b)
        self.assertAlmostEqual(relative([0,0,179],[0,0,-179])[2],.2)

    def test_policy_gain(self):
        samples = np.array([[[1,0,0],[2,0,0]],[[0,-1,0],[0,-1,0]]])
        weights = train(samples)
        for goal in ([0,0,0],[3,0,0],[0,-2,1]):
            expected = np.dot(goal,goal)-((goal-samples)**2).sum(-1).mean(-1)
            np.testing.assert_allclose(np.r_[goal,1.]@weights,expected,atol=1e-9)
