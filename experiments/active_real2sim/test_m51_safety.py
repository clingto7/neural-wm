import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

import m51_safety as safety
import m51_scene
from m4_world import World
from test_m51_scene import frame


class SafetyTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory())) / "world"
        self.obs = frame()
        saved = m51_scene.estimate(self.obs)
        m51_scene.export(saved, os.environ["M4_PANDA"], directory)
        self.world = World(directory)

    def test_repeatable_motion_from_current_encoder(self):
        self.obs["frame"] = 80
        self.obs["encoder"]["joint_rad"][0] += .4
        def plan(seed):
            return safety.plan(self.world, self.obs, seed, deadline=580)
        action = plan(7)
        self.assertEqual(action, plan(7))
        self.assertNotEqual(action, plan(8))
        point, = action["points"]
        self.assertEqual(point["frame"], 580)
        delta = np.subtract(point["target"], self.obs["encoder"]["joint_rad"])
        self.assertTrue(0 < max(abs(delta)) <= .25)

    def test_no_partial_packet_when_budget_short(self):
        self.obs["frame"] = 1
        self.assertIsNone(safety.plan(self.world, self.obs, 7, deadline=500))

    def test_system0_rejects_limit_and_unreachable_pose(self):
        for level, target in [("L0", [4.] * 7), ("L1", [2., 2., 2., 1., 0., 0., 0.])]:
            packet = dict(op="trajectory", level=level, points=[dict(frame=500, target=target)])
            self.assertFalse(safety.safe(self.world, self.obs, packet, 500))

    def test_clearance_can_eliminate_all_candidates(self):
        self.assertIsNotNone(safety.plan(self.world, self.obs, 7, 500))
        self.assertIsNone(safety.plan(self.world, self.obs, 7, 500, clearance_m=.5))

    def test_light_contact_is_opt_in_for_l1_waypoints(self):
        servo = self.world.system0
        def pose(y):
            return np.array([.04, y, .032, 0., 1., 0., 0.])
        q = servo.solve(pose(-.04), self.world.data.qpos[:7])
        self.obs["encoder"]["joint_rad"] = q.tolist()
        packet = dict(op="trajectory", level="L1", points=[
            dict(frame=600, target=pose(-.02).tolist()),
            dict(frame=1400, target=pose(.005).tolist())])
        self.assertFalse(safety.safe(self.world, self.obs, packet, 1400, .028))
        self.assertTrue(safety.safe(self.world, self.obs, packet, 1400, .028,
                                    light_contact=True))
        model = self.world.model
        tip = model.geom("tip").id
        body = model.body("estimate").id
        self.assertTrue(any(c.dist <= 0 and tip in c.geom and body in model.geom_bodyid[c.geom]
                            for c in self.world.data.contact))
        self.assertGreater(self.world.data.qpos[8] - self.world.initial["qpos"][8], .001)
        for point in packet["points"]:
            point["frame"] //= 5
        self.world.reset(joints=q)
        self.world.system0.submit(packet)  # within the arm's limits
        self.assertFalse(safety.safe(self.world, self.obs, packet, 1400, light_contact=True))

    def test_reject_object_near_table_edge_even_with_center_supported(self):
        # Synthetic silhouette spans x=.025 to .125 m.
        table = self.world.model.geom("table")
        table.size[0] = .13
        self.assertIsNone(safety.plan(self.world, self.obs, 7, 500, light_contact=True))
