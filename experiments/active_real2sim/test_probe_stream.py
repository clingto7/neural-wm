import unittest
from probe_stream import commands


class ProtocolTape(unittest.TestCase):
    def test_continuous_sweep_keeps_one_world(self):
        plan = list(commands("continuous"))
        self.assertEqual([r["op"] for r in plan], ["sense", "trajectory", "trajectory",
                                                  "sense", "trajectory", "trajectory", "sense"])
        self.assertEqual(list(commands("train")), plan[:4])
        self.assertNotEqual(list(commands("held")), plan[:4])
        self.assertTrue(all(set(r) <= {"op", "level", "waypoints"} for r in plan))
        with self.assertRaises(ValueError):
            list(commands("oracle"))
