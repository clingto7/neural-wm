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

    def test_new_cases(self):
        from exploration import V1, V2
        self.assertEqual(len(set(V2)),12)
        self.assertTrue(set(V2).isdisjoint(V1))
        for mu,x,y in V2:
            self.assertIn((mu,-x,y),V2)
            self.assertFalse(np.any(np.all(DENSE == [mu,x,y],axis=1)))

    def test_ranking_ties_and_direction(self):
        from exploration_summary import concordance
        spread = {1:1,2:2,3:3}
        gain = {1:np.array([0,2]),2:np.array([1,1]),3:np.array([1,0])}
        np.testing.assert_array_equal(concordance(spread,gain), [[2,0],[0,3],[1,0]])
