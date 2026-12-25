import copy
import unittest

import torch
import m51_visual as visual


class Visual(unittest.TestCase):
    def setUp(self):
        self.world = dict(boxes_m=[[-.1, -.05, 0, .1, .05, .1]], rgb=[255, 0, 0],
                          origin_m=[0, 0, 0])
        self.camera = dict(K=[[50, 0, 16], [0, 50, 16], [0, 0, 1]],
                           world_T_camera=[[1, 0, 0, .05], [0, -1, 0, 0],
                                           [0, 0, -1, 1], [0, 0, 0, 1]])

    def test_shifted_view(self):
        before = copy.deepcopy(self.world)
        cloud = visual.build(self.world)
        rgb, depth, alpha = visual.render(cloud, torch.zeros(4), self.camera, (32, 32))
        self.assertGreater(alpha[16, 13], .9)
        self.assertLess(alpha[16, 25], .01)
        self.assertAlmostEqual(float(depth[16, 13]), .9, places=3)
        self.assertTrue(torch.allclose(rgb[16, 13], torch.tensor([alpha[16, 13], 0, 0])))
        self.assertEqual(self.world, before)

    def test_pose_signal(self):
        cloud = visual.build(self.world, .02)
        pose = torch.zeros(4, dtype=torch.double)
        target = visual.render(cloud, pose, self.camera, (32, 32))[2]
        pose += torch.tensor([.01, .005, .01, .15])
        status, grad = visual.gradient(cloud, pose, self.camera, target)
        self.assertEqual(status, "ok")
        self.assertGreater(grad[0], 0)
        self.assertGreater(grad[3], 0)

    def test_mjx_quaternion(self):
        cloud = visual.build(self.world, .02)
        def render(p):
            return visual.render(cloud, torch.tensor(p, dtype=torch.double), self.camera, (32, 32))
        _, depth, alpha = render([0, 0, 0, 2, 0, 0, 0])
        torch.testing.assert_close(alpha, render([0, 0, 0, 0])[2])
        # 180 degrees around x puts the local top below the origin.
        self.assertAlmostEqual(render([0, 0, 0, 0, 1, 0, 0])[1][16, 13].item(), 1.1)

    def test_missing_visual_evidence(self):
        cloud = visual.build(self.world, .02)
        p = torch.zeros(4)
        mask = visual.render(cloud, p, self.camera, (32, 32))[2]
        self.assertEqual(visual.gradient(cloud, p, self.camera, mask*0), ("no_foreground", None))
        self.assertEqual(visual.gradient(cloud, p, self.camera, mask,
                                         occluder=torch.full_like(mask, .5)), ("occluded", None))
        p[2] = 2
        self.assertEqual(visual.gradient(cloud, p, self.camera, mask), ("out_of_view", None))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA gsplat")
    def test_cuda_pose(self):
        from m51_visual_check import check
        self.assertEqual(check(self.world, 48, "gsplat")[0]["status"], "ok")
