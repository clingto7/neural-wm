import unittest
import numpy as np
from second_push import choose, disagreement, TRAIN, DENSE
from protocol import STEPS


class TestPlanner(unittest.TestCase):
    def test_quaternion_sign_and_spread(self):
        q = np.tile([0.,0.,0.,1.,0.,0.,0.], (2,31,1))
        q[0,:,3] = -1
        self.assertAlmostEqual(disagreement(q), 0.)
        q[1,:,0] = .006
        self.assertAlmostEqual(disagreement(q), 3.)

    def test_uses_commands_only(self):
        class Dummy:
            def forecast(self, command, theta):
                q = np.tile([0.,0.,0.,1.,0.,0.,0.], (STEPS+1,1))
                if command[-1,0] < 0:
                    q[:,0] = theta[0]
                return q
        result = choose(Dummy(), DENSE[[0,-1]])
        self.assertEqual(len(result["spread"]), len(TRAIN)-1)
        self.assertEqual(result["index"], 2)
