"""Geometry regression tests independent of Blender and object identities."""
import unittest
import numpy as np
from surfaces import HEIGHT,PITCH,obstacles,footprint,pixels

class DepthTest(unittest.TestCase):
    def test_move_resize_and_occlusion(self):
        for dy,dx,width in [(0,0,50),(20,-23,76)]:
            z=np.full((120,190),HEIGHT)
            h=.58
            y,x=20+dy,65+dx
            z[y:y+55,x:x+width]=HEIGHT-h
            z[y+7:y+19,x+10:x+18]-=.13
            z[y+27:y+38,x+24:x+30]-=.21
            z[2:6,2:6]=HEIGHT-h-.2  # unconnected foreground
            mask=np.isclose(z,HEIGHT-h)
            self.assertTrue(footprint(mask)[y+10,x+12])
            self.assertFalse(mask[y+10,x+12])
            self.assertFalse(footprint(mask)[4,4])
            empty=np.empty((0,2))
            props=obstacles(z,h,mask,empty)
            self.assertEqual(len(props),2)
            centre=[(x+14-95)*PITCH,(60-y-13)*PITCH]
            np.testing.assert_allclose(props[0],[*centre,h+.065,.02,.03,.065])
            np.testing.assert_allclose(obstacles(z,h,mask,np.array([centre])),props[1:])
            self.assertEqual(obstacles(np.where(mask,HEIGHT-h,HEIGHT),h,mask,empty),[])

    def test_out_of_frame_does_not_wrap(self):
        _,_,valid=pixels(np.array([[0,0],[-1.,0.],[0,2.]]),(120,190))
        self.assertEqual(valid.tolist(),[True,False,False])
