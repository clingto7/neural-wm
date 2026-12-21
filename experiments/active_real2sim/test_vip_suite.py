from pathlib import Path
import tempfile
import unittest
import numpy as np
from vip_client import observe, publish, submit
from vip_suite import relative, residual, scenario, values, rank


class SuiteTest(unittest.TestCase):
    def test_local_goal_composition(self):
        p,q,g = [17,-15,175],[23,-20,-155],[5,40,178]
        np.testing.assert_allclose(residual(relative(p,g),relative(p,q)),relative(q,g))

    def test_two_step_detour(self):
        # One push must initially increase error to solve the goal in two.
        delta = np.array([[3.,0,0],[-2.,0,0]])
        x = np.array([1.,0,0])
        V = values(delta)
        self.assertEqual(rank(x,delta,V,1),[])
        self.assertEqual(set(rank(x,delta,V,2)),{0,1})
        self.assertEqual(rank(np.zeros(3),delta,V,3),[])

    def test_mailbox(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(observe(root),{"pending":0})
            packet = dict(step=0,options=[[10,0,0,0,0,0,0]])
            publish(root/"obs-0.json",packet)
            self.assertEqual(observe(root),packet)
            with self.assertRaises(ValueError):
                submit(root,0,4)
            submit(root,0,10)
            with self.assertRaises(FileExistsError):
                submit(root,0,-1)
            self.assertEqual(observe(root),{"pending":1})
            publish(root/"done.json",{"done":True})
            self.assertEqual(observe(root),{"done":True})

    def test_settings(self):
        self.assertEqual(len({scenario(i)[0] for i in range(3)}),3)
