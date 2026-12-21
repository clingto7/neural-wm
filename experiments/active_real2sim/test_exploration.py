import unittest
import numpy as np
from exploration import ACTIONS, HELD, branch, START, DENSE


class ExplorationTest(unittest.TestCase):
    def test_matched_commands(self):
        self.assertFalse(set(ACTIONS).intersection(HELD))
        for x,y,t in ACTIONS:
            self.assertAlmostEqual(np.linalg.norm(np.array([x,y])-START),.19)
            self.assertEqual(t,96)

    def test_only_selected_observations(self):
        calls = []
        def evidence(j):
            calls.append(j)
            return np.arange(len(DENSE),dtype=float)
        def forecasts(j):
            q = np.zeros((len(DENSE),2,7))
            q[:,:,3] = 1.
            q[:8,:,0] = j*np.arange(8)[:,None]
            q[8:,:,0] = 100*(4-j)
            return q
        for mode, expected in (("active",[0,4,3]),("prior",[0,1,2])):
            calls.clear()
            row = branch(evidence,forecasts,mode)
            self.assertEqual(calls,expected)
            self.assertEqual([s["action"] for s in row["steps"]],expected)
