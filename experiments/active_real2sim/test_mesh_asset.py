import unittest
import numpy as np
from mesh_asset import partition


class FootprintTest(unittest.TestCase):
    def test_generic_nonoverlapping_cover(self):
        for kind in range(3):
            mask = np.ones((48,64),np.uint8)
            if kind:
                mask[:32,16:48] = 0
            if kind==2:
                mask[:32,48:] = 0
            cover = np.zeros_like(mask)
            for x,y,w,h in partition(mask):
                cover[y:y+h,x:x+w] += 1
            np.testing.assert_array_equal(cover,mask)

    def test_empty(self):
        with self.assertRaises(ValueError):
            partition(np.zeros((40,40),np.uint8))
