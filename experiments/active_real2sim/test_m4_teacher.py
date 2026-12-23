from pathlib import Path
import tempfile
import unittest

import numpy as np

from m4_stroke import commands
from m4_teacher import Expert, fit, relative, reward


class TeacherTest(unittest.TestCase):
    def test_goal_conditioned_terminal_q(self):
        rows = [dict(start=[0.,0.,0.], final=[x,.13,0.], ok=True,
                     goal=[.03*np.sin(t),.13+.02*np.sin(2*t),.2*np.cos(t)],
                     action=[x*10,0.,0.]) for t in range(12) for x in (-.03,.03)]
        with tempfile.TemporaryDirectory() as root:
            file = Path(root)/"agent.npz"
            fit(rows,file)
            expert = Expert(file)
            for x in (-.03,.03):
                self.assertAlmostEqual(expert.predict([0,0,0],[x,.13,0])[0], x*10)
                self.assertAlmostEqual(expert.predict([.02,0,0],[x+.02,.13,0])[0], x*10)
                self.assertEqual(reward([x,.13,0],[x,.13,0]),0.)
        np.testing.assert_allclose(relative([0,0,np.pi/2],[0,.1,np.pi/2]),[.1,0.,0.],atol=1e-12)

    def test_public_actions(self):
        req = commands([0.,0.,0.],[0.,0.,0.])
        self.assertEqual([r["level"] for r in req],["L1","L1"])
        with self.assertRaises(ValueError):
            commands([0.,0.,0.],[np.nan,0.,0.])
