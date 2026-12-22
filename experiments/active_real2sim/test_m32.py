import unittest

from m32 import initialize, update


WORLD = dict(version="m31-rgbd-2", origin_m=[0, 0, .4],
             boxes_m=[[0, 0, 0, .2, .1, .04]])


class PhysicsProtocol(unittest.TestCase):
    def test_independent_starts_and_frozen_parameters(self):
        a = initialize(WORLD, mass=1., opened=["table_friction"])
        b = initialize(WORLD, mass=2., opened=["mass"])
        self.assertEqual(len(a["values"]), 14)
        self.assertAlmostEqual(a["values"]["com_x"], .1)
        self.assertAlmostEqual(b["values"]["Izz"], 2*(.2**2+.1**2)/12)
        changed = update(a, {"table_friction": .7})
        self.assertEqual(changed["values"]["table_friction"], .7)
        self.assertEqual(a["values"]["table_friction"], .5)
        with self.assertRaises(ValueError):
            update(a, {"mass": 2})

    def test_invalid_candidates_and_ranges(self):
        for options in [dict(values={"Ixy": .1}), dict(values={"Izz": .1}),
                        dict(mass=-1), dict(bounds={"mass": [-1, 1]}),
                        dict(bounds={"tool_restitution": [.5, .2]}),
                        dict(opened=["bogus"]), dict(values={"com_z": float("nan")})]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                initialize(WORLD, **dict({"mass": 1, "opened": []}, **options))

    def test_snapshot_replays_geometry_and_pair_laws(self):
        import json
        import xml.etree.ElementTree as ET
        from m32 import snapshot, model_xml
        belief = initialize(WORLD, mass=1, opened=[], values={"tool_friction": .2,
                                                              "tool_restitution": .6})
        saved = json.loads(json.dumps(snapshot(WORLD, belief)))
        root = ET.fromstring(model_xml(saved))
        tool = root.find(".//geom[@name='tool']")
        self.assertEqual(tool.get("type"), "capsule")
        self.assertEqual(list(map(float, tool.get("size").split())), [.012, .012])
        self.assertEqual(root.find(".//geom[@name='table']").get("pos"), "0 0 0.4")
        pairs = {p.get("geom1"): p for p in root.findall("contact/pair")}
        self.assertEqual(float(pairs["tool"].get("friction").split()[0]), .2)
        self.assertEqual(float(pairs["table"].get("friction").split()[0]), .5)
        self.assertNotEqual(pairs["tool"].get("solref"), pairs["table"].get("solref"))
        self.assertEqual(root.find(".//inertial").get("mass"), "1")
