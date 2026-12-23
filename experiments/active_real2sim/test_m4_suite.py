import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from geometry import Solid
from m4_eval import overlap
from m4_suite import build, select
from m4_tasks import place_markers
from test_m4_tasks import run, END


class PairingTest(unittest.TestCase):
    def test_isolation(self):
        suite = build(9, 3, 2, 12, 4)
        objects = suite["objects"]
        self.assertEqual(len(objects), 8)
        self.assertEqual(objects[0]["shape"], objects[2]["shape"])
        self.assertEqual(objects[0]["seed"], objects[2]["seed"])
        self.assertNotEqual(objects[0]["friction"], objects[2]["friction"])
        self.assertNotEqual(objects[0]["ballast"], objects[2]["ballast"])
        self.assertEqual(len(set(tuple(o["shape"]) for o in objects)), 7)
        self.assertTrue(all(o["group"] == "unseen" for o in objects[4:]))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"fixture"
            data = json.dumps(suite).encode()
            path.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            for task in ("pose", "region"):
                self.assertEqual(select(path, digest, 0, task), (suite, objects[0]))
                reply = run([END], task)[0][0]
                self.assertEqual(reply["brief"], suite["tasks"][task])
                self.assertNotIn(str(objects[0]["seed"]), json.dumps(reply))
            path.write_bytes(data+b" ")
            with self.assertRaises(ValueError):
                select(path, digest, 0, "pose")

    def test_goal_matches_scoring(self):
        import mujoco as mj
        from scene import model
        from m24_life_demo import markings
        for obj in build(9, 2, 1, 16, 2)["objects"]:
            shape = Solid(*obj["shape"])
            m = model(obj["friction"], shape=shape, configure=markings)
            d = mj.MjData(m)
            for x, y, a in [[.01, .13, .29], [-.02, .12, -.15]]:
                goal = [x, y, a]
                q = [np.cos(a/2), 0., 0., np.sin(a/2)]
                pos = [x, y, .02]
                place_markers(m, goal)
                d.qpos[2:] = [*pos, *q]
                mj.mj_forward(m, d)
                for name in ("bar","stem"):
                    marker = "pose_"+name
                    np.testing.assert_allclose(d.geom(marker).xpos[:2], d.geom(name).xpos[:2])
                    np.testing.assert_allclose(d.geom(marker).xmat, d.geom(name).xmat)
                    np.testing.assert_allclose(m.geom(marker).size[:2], m.geom(name).size[:2])
                row = dict(object_xyz_m=pos, object_quat_wxyz=q)
                self.assertAlmostEqual(overlap("pose", row, goal, shape), 1.)
