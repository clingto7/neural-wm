import unittest
from unittest.mock import patch

import numpy as np
from m4_side import forward, side, stroke


class SideTest(unittest.TestCase):
    def setUp(self):
        self.boxes = np.array([[-.03,-.128,0.,.03,.022,.037],
                               [-.10,.022,0.,.10,.072,.037]])

    @patch("m4_side.forecast",return_value=np.zeros(3))
    def test_move_forward_then_correct_observed_residual(self, predict):
        goal = np.array([.04,.14,.12])
        first = forward(None,self.boxes,np.zeros(3),goal)
        self.assertTrue(first)
        self.assertTrue(all(o["b"][1]>o["a"][1] for o in first))
        for sign in (-1,1):
            state = goal-[sign*.03,0.,.12]
            plans = side(None,self.boxes,state,goal)
            self.assertTrue(plans)
            for o in plans:
                self.assertGreater(sign*(o["b"][0]-o["a"][0]),0.)
                request = stroke(o["a"],o["b"],o["ticks"])
                self.assertEqual(request["level"],"L1")
                self.assertEqual(request["waypoints"][-1]["target"],[0.,-.16,.19])
        self.assertTrue(predict.called)

    def test_near_target_skips_unsupported_forward_motion(self):
        with self.assertRaises(ValueError):
            forward(None,self.boxes,np.zeros(3),np.zeros(3))
