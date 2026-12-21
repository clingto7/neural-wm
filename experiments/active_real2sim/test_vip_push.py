import unittest
from xml.etree import ElementTree as ET
import numpy as np
from vip_push import BLOCK, WEIGHTS, center, fixture


class VipTest(unittest.TestCase):
    def test_center_rotates(self):
        np.testing.assert_allclose(center([1,2,90],BLOCK),[1-225/7,2,90])
        np.testing.assert_allclose(center([0,0,0],"L"),[240/7,180/7,0])

    def test_paired_xml(self):
        xml = """<mujoco><option/><worldbody><geom name="table"/><body name="object">
            <geom mass=".16"/><geom mass=".12"/></body></worldbody></mujoco>"""
        for location in WEIGHTS:
            a,b = [ET.fromstring(fixture(xml,location,v)) for v in (False,True)]
            for root in (a,b):
                self.assertAlmostEqual(sum(float(g.get("mass")) for g in root.findall(".//body/geom")),.265)
                weight = root.find(".//geom[@name='weight']")
                self.assertEqual((weight.get("contype"),weight.get("conaffinity")),("0","0"))
                weight.attrib.pop("rgba")
            self.assertEqual(ET.tostring(a),ET.tostring(b))
