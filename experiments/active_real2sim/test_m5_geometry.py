import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import shapely as sh

from m5_geometry import Fixture, load_asset, projected, score
from m5_tasks import plan


class Geometry(unittest.TestCase):
    def test_scoring(self):
        shape = sh.box(-1, -1, 1, 1)
        for x, iou, coverage in [(0, 1, 1), (1, 1 / 3, 0.5), (3, 0, 0)]:
            for task, expected in [("pose", iou), ("region", coverage)]:
                self.assertAlmostEqual(score(shape, shape, [x, 0], [0, 0, 0], task, 1), expected)
        asset, shape, _ = load_asset(24)
        self.assertLess(shape.area, shape.convex_hull.area)
        asset.boxes = np.repeat(asset.boxes, 2, axis=0)
        self.assertAlmostEqual(projected(asset).area, shape.area)

    def test_invalid_mesh(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "broken.obj"
            path.write_text("v 0 0 0\n")
            with self.assertRaises(ValueError):
                load_asset(24, path)

    def test_sampler(self):
        for seed in range(32):
            _, shape, _ = load_asset(seed)
            rig = SimpleNamespace(
                seed=seed, shape=shape, center=np.zeros(2), half_size=np.full(2, 0.31)
            )
            pairs = [plan(rig, i) for i in range(12)]
            directions = []
            for i, (start, goal, half, _) in enumerate(pairs):
                np.testing.assert_array_equal(start, plan(rig, i)[0])
                self.assertEqual(goal, plan(rig, i, 2)[1])
                self.assertLess(
                    np.max(abs(start[:2]))
                    + np.max(np.linalg.norm(np.array(shape.convex_hull.exterior.coords), axis=1)),
                    0.29,
                )
                directions.append(goal[:2] - start[:2])
            self.assertTrue(np.all(np.min(directions, 0) < 0))
            self.assertTrue(np.all(np.max(directions, 0) > 0))

    @unittest.skipUnless(os.getenv("M4_PANDA"), "requires Panda")
    def test_estimate(self):
        from m4_world import World, export
        from m5_control import Servo
        from m23_trajectory import PandaPlant, Trajectories
        from m32 import initialize, snapshot

        panda = Path(os.environ["M4_PANDA"])
        rig = Fixture(
            SimpleNamespace(seed=24, split="dev", panda=panda, mesh=None, scale=1.0, bullet=False)
        )
        world = {
            "version": "m31-rgbd-2",
            "origin_m": [0.0, 0.0, 0.0],
            "boxes_m": [[-0.05, -0.08, 0.0, 0.05, 0.08, 0.04]],
        }
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "estimate"
            export(snapshot(world, initialize(world, mass=0.2, opened=[])), panda, path)
            estimate = World(path)
            a = Servo(Trajectories(PandaPlant(rig), 2))
            b = estimate.system0
            self.assertEqual(a.capabilities(), b.capabilities())
            q = rig.rest.copy()
            q[0] += 0.04
            for target, mode, end, n in [
                (q.tolist(), "L0", 300, 80),
                ([0.005, -0.16, 0.19, 0, 1, 0, 0], "L1", 450, 370),
            ]:
                req = {
                    "op": "trajectory",
                    "level": mode,
                    "points": [{"frame": end, "target": target}],
                }
                self.assertEqual(a.submit(req), b.submit(req))
                for _ in range(n):
                    for servo in (a, b):
                        servo.tick(lambda *_: None)
                    np.testing.assert_allclose(
                        rig.data.qpos[:7], estimate.data.qpos[:7], rtol=0, atol=1e-7
                    )
            self.assertEqual(a.frame, 450)
            for servo in (a, b):
                with self.assertRaises(ValueError):
                    servo.submit(req)
            b.submit(
                {
                    "op": "trajectory",
                    "level": "L0",
                    "points": [{"frame": 700, "target": q.tolist()}],
                }
            )
            estimate.reset()
            self.assertEqual(b.frame, 0)
            self.assertFalse(b.pending)
            np.testing.assert_array_equal(b.ref, estimate.data.qpos[:7])
            estimate.close()

    @unittest.skipUnless(os.getenv("M4_PANDA"), "requires Panda")
    def test_motion_deadline_independent_of_hidden_speed(self):
        from m5_control import Servo
        from m23_trajectory import PandaPlant, Trajectories

        rig = Fixture(
            SimpleNamespace(
                seed=24,
                split="dev",
                panda=Path(os.environ["M4_PANDA"]),
                mesh=None,
                scale=1.0,
                bullet=False,
            )
        )
        servo = Servo(Trajectories(PandaPlant(rig), 1))
        for index, speed in enumerate((0.0, 0.1)):
            rig.data.qvel[7] = speed
            frame = index * 2
            ack = servo.submit(
                {
                    "op": "trajectory",
                    "level": "L0",
                    "points": [
                        {"frame": frame + 1, "target": rig.rest.tolist()},
                        {"frame": frame + 2, "target": rig.rest.tolist()},
                    ],
                }
            )
            self.assertEqual(ack["through"], frame + 2)
            for _ in range(2):
                servo.tick(lambda *_: None)
            self.assertFalse(servo.pending)
            self.assertEqual(servo.frame, frame + 2)
        self.assertGreater(rig.data.qvel[7], 0.001)
