import os
import unittest

import numpy as np

import m32
from p17_full import checked_model
from p17_full_check import metrics
from p17_window_check import load


class Parity(unittest.TestCase):
    def test_identical_and_bad_contact(self):
        q = np.tile([0., 0, 0, 1, 0, 0, 0], (11, 1))
        times = .001*np.arange(1, 11)
        hits = np.zeros(10, bool)
        self.assertEqual(metrics(q, hits, q, hits, times)["failed"], [])
        other = q.copy()
        other[-1, 1] = .002
        self.assertEqual(set(metrics(q, hits, other, ~hits, times)["failed"]),
                         {"onset_ms", "position_m", "disagreement"})
        other[-1, 1] = np.nan
        with self.assertRaises(ValueError):
            metrics(q, hits, other, hits, times)

    @unittest.skipUnless(os.getenv("P17_CONTINUOUS"), "requires public continuous dev capture")
    def test_nondefault_materials_and_inertia(self):
        saved = load(os.environ["P17_CONTINUOUS"])[0]["saved"]
        v = saved["belief"]["values"]
        changes = dict(mass=v["mass"]*1.1, table_friction=.31, tool_friction=.42,
                       table_restitution=.11, tool_restitution=.23)
        changes.update({k:v[k]+.0001*(i+1) for i,k in enumerate(m32.COM)})
        changes.update({k:v[k]*1.05+1e-8*(i+1) for i,k in enumerate(m32.INERTIA)})
        self.assertEqual(set(changes), set(m32.NAMES))
        m = checked_model(dict(saved, belief=m32.update(saved["belief"], changes)))
        self.assertEqual(m.npair, 2*len(saved["world"]["boxes_m"]))
