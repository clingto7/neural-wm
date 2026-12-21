import unittest
import numpy as np
from belief import Belief, PRIOR, SCALE, GRID


def quadratic(center, weights):
    def score(x, grad=False):
        delta = (x-center)/SCALE
        loss = np.sum(weights*delta**2)
        return (loss, 2*weights*delta/SCALE) if grad else loss
    return score


class TestBelief(unittest.TestCase):
    def test_complementary_observations(self):
        target = np.array([.44, .01, -.015])
        a = quadratic(target, np.array([1.,0.,0.]))
        b = quadratic(target, np.array([0.,1.,1.]))
        state = Belief()
        first = state.update(a)
        second = state.update(b)
        self.assertEqual(first["round"], 1)
        self.assertEqual(second["round"], 2)
        np.testing.assert_array_equal(second["cumulative"], target)
        np.testing.assert_array_equal(second["estimate"], target)
        np.testing.assert_allclose(state.losses, [a(x)+b(x) for x in GRID])
        self.assertNotEqual(second["latest"], target.tolist())
        reverse = Belief()
        reverse.update(b)
        reverse.update(a)
        np.testing.assert_array_equal(reverse.losses, state.losses)

    def test_invalid_evidence_does_not_change_state(self):
        state = Belief()
        with self.assertRaises(FloatingPointError):
            state.update(lambda x: np.nan)
        self.assertEqual(len(state.history), 0)
        np.testing.assert_array_equal(state.best, PRIOR)

    def test_weak_signal(self):
        state = Belief()
        row = state.update(quadratic(np.zeros(3), np.zeros(3)))
        np.testing.assert_array_equal(row["estimate"], PRIOR)
        self.assertEqual(row["accepted"], 0)

    def test_step_reduces_prefix_loss(self):
        state = Belief()
        score = quadratic(PRIOR+.5*SCALE, np.ones(3))
        row = state.update(score)
        self.assertGreater(row["accepted"], 0)
        self.assertLess(row["mean_loss"], min(row["grid_loss"]))
