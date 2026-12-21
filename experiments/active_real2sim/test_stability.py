import unittest
import numpy as np
from stability import accumulate, COARSE, DENSE, GRID


class TestEvidence(unittest.TestCase):
    def test_subset_and_score_order(self):
        np.testing.assert_array_equal(DENSE[COARSE], GRID)
        self.assertEqual(len(np.unique(DENSE, axis=0)), 125)
        initial = np.zeros(len(DENSE))
        a = np.arange(len(DENSE), dtype=float)
        b = a[::-1]*2
        scores, _, _ = accumulate(initial, a)
        total, fine, coarse = accumulate(scores, b)
        np.testing.assert_array_equal(total, a+b)
        np.testing.assert_array_equal(scores, a)
        np.testing.assert_array_equal(coarse, GRID[-1])
        np.testing.assert_array_equal(fine, DENSE[-1])

    def test_corruption(self):
        zeros = np.zeros(len(DENSE))
        for bad in [zeros-1, zeros+np.nan, zeros[:-1]]:
            with self.assertRaises(ValueError):
                accumulate(zeros, bad)
