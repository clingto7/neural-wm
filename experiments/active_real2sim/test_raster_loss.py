import unittest

import numpy as np

from test_m31_world import camera, packet


class RasterLoss(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        self.world = dict(origin_m=[.4, .3, .01],
                          boxes_m=[[-.05, -.04, 0, .03, .05, .04],
                                   [.03, -.02, 0, .05, .02, .02]])

    def test_project_matches_strided_observation_rays(self):
        import torch
        from raster_loss import _project
        from m33_depth import observation

        frame = camera(0)
        frame.update(rgb=packet(np.zeros((61, 101, 3), 'u1')),
                     depth_m=packet(np.full((61, 101), .99, '<f4')))
        # First corner after a quarter turn and translation projects to (24,12).
        poses = torch.tensor([[[0, -1, .036], [1, 0, .088], [0, 0, 1]]],
                             dtype=torch.float64, requires_grad=True)
        vertices, faces, shape, resolution = _project(self.world, [frame], poses)
        self.assertEqual(shape, (31, 51))
        self.assertEqual(resolution, (32, 56))
        np.testing.assert_array_equal(faces, [[0,1,2], [0,2,3], [4,5,6], [4,6,7]])
        v = vertices[0, 0]
        pixel = (v[:2]/v[3]+1)*v.new_tensor(resolution[::-1])/2-.5
        np.testing.assert_allclose(pixel.detach(), [12, 6])
        obs = observation(self.world, frame)
        ray = obs['ray'].reshape(*shape, 3)[6, 12]
        np.testing.assert_allclose(obs['eye']+ray*v[3].item(), [.076, .038, .05])
        self.assertAlmostEqual(vertices[0, 4, 3].item(), .97)
        grad, = torch.autograd.grad(pixel[0], poses)
        self.assertAlmostEqual(grad[0, 0, 2].item(), 50/.95)

    def test_surface(self):
        import torch
        from raster_loss import _project
        poses=torch.eye(3,dtype=torch.float64)[None]
        surface=dict(vertices=[[0,0,.03],[.01,0,.03],[0,.01,.025]],faces=[[0,1,2]])
        w=dict(self.world,surface=surface)
        vertices,faces,*_=_project(w,[camera(0)],poses)
        np.testing.assert_allclose(vertices[0,:,3],[.96,.96,.965])
        surface['faces']=[[0,1,3]]
        with self.assertRaises(ValueError):
            _project(w,[camera(0)],poses)

    def test_cuda_gradient_to_cpu(self):
        import torch
        from raster_loss import loss
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        try:
            import nvdiffrast.torch
        except ImportError:
            self.skipTest('nvdiffrast unavailable')
        poses = torch.eye(3, dtype=torch.float64).repeat(2, 1, 1)
        poses[:, 0, 2] = .017
        poses.requires_grad_()
        total, result, parts = loss(self.world, dict(frames=[camera(0), camera(1)]), poses)
        self.assertIs(result, poses)
        self.assertEqual(total.device.type, 'cpu')
        self.assertEqual(total.dtype, torch.float64)
        self.assertAlmostEqual(total.item(), (parts['mask']+625*parts['depth_m2']).item())
        self.assertEqual([o['foreground'] for o in parts['counts']], [100, 100])
        for term in (parts['mask'], parts['depth_m2'], total):
            grad, = torch.autograd.grad(term, poses, retain_graph=True)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad[:, :2, 2].abs().sum().item(), 0.)
