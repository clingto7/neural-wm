from contextlib import closing
import unittest

import mujoco as mj
import numpy as np

from m4_batch import NativeBatch, state


def toy():
    xml = '<mujoco><worldbody>'
    for i in range(7):
        xml += f'<body><joint name="j{i}"/><geom type="sphere" size=".01" contype="0" conaffinity="0"/></body>'
    xml += '<body pos="0 0 1"><freejoint/><geom type="box" size=".1 .1 .1"/></body></worldbody><actuator>'
    return mj.MjModel.from_xml_string(xml+''.join(f'<motor joint="j{i}"/>' for i in range(7))+'</actuator></mujoco>')


class BatchTest(unittest.TestCase):
    def test_isolation_and_rejection(self):
        m = toy()
        x = np.tile(state(m, mj.MjData(m)), (3,1))
        u = np.zeros((3, 10, 20))
        x[0,8] = .2
        with closing(NativeBatch([m]*3)) as b:
            y = b.run(x,u)
            np.testing.assert_array_equal(y,b.run(x,u))
            np.testing.assert_array_equal(y[1],y[2])
            self.assertAlmostEqual(y[0,-1,8],.2)
            self.assertAlmostEqual(y[1,-1,8],0.)
            with self.assertRaises(ValueError):
                b.run(x,u[:2])
            u[0,0,0] = np.nan
            with self.assertRaises(ValueError):
                b.run(x,u)
