import unittest

import numpy as np

from test_m31_world import camera, packet


class DepthProtocol(unittest.TestCase):
    def test_raw_top_observation_excludes_occluder_and_missing_depth(self):
        from m33_depth import observation
        frame = camera(0)
        depth = np.ones((32, 32), '<f4')
        depth[0, :7] = [.96, .7, np.nan, np.inf, 0, -1, 84.42]
        frame['depth_m'] = packet(depth)
        world = dict(origin_m=[0, 0, 0], boxes_m=[[-.05,-.04,0,.03,.05,.04]])
        obs = observation(world, frame)
        self.assertEqual(obs['counts'], dict(valid=1018, foreground=1, occluded=1, invalid=5))
        del frame['depth_m']
        self.assertEqual(observation(world, frame)['counts']['invalid'], 1024)

    def test_depth_only_gradient_and_weighted_objective(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        from test_m33 import PublicSweep
        from m33 import clip_loss
        world = dict(origin_m=[0,0,0], boxes_m=[[-.05,-.04,0,.03,.05,.04]])
        clip = PublicSweep().clip()
        mu = torch.tensor(.5, dtype=torch.float64, requires_grad=True)
        values = dict(table_friction=mu, tool_friction=.4, com_x=0., com_y=0.)
        def run(x, weights):
            return clip_loss(world, clip, dict(values, table_friction=x), weights=weights)
        loss, _, scores = run(mu, (2.,3.))
        self.assertAlmostEqual(loss.item(), 2*scores['mask'].item()+3*scores['depth_m2'].item())
        grad, = torch.autograd.grad(scores['depth_m2'], mu)
        self.assertGreater(abs(grad.item()), 1e-10)
        fd = (run(mu+1e-5,(0,1))[0]-run(mu-1e-5,(0,1))[0])/2e-5
        self.assertAlmostEqual(grad.item(), fd.item(), delta=abs(fd.item())*.01)
        for frame in clip['frames']:
            del frame['depth_m']
        loss, _, scores = run(mu, (1,1))
        self.assertEqual(loss.item(), 0.)
        self.assertEqual(torch.autograd.grad(loss, mu)[0].item(), 0.)

    def test_paired_cli_keeps_both_frozen_results(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        import json
        import tempfile
        from pathlib import Path
        from test_m33 import sweep
        from m32 import snapshot, initialize
        from m33_depth_demo import main
        with tempfile.TemporaryDirectory() as directory:
            start, train, held = [Path(directory)/n for n in ('start','train','held')]
            world = dict(version='m31-rgbd-2', origin_m=[0,0,0], boxes_m=[[-.05,-.04,0,.03,.05,.04]])
            start.write_text(json.dumps(snapshot(world, initialize(world, mass=.2, opened=['table_friction']))))
            for path, height in ((train,.03),(held,.25)):
                path.write_text('\n'.join(map(json.dumps,sweep(height))))
            args = [str(start), str(train), str(held), '--steps','1']
            report = main(args)
            for run in report['runs'].values():
                self.assertEqual(len(run['history']), 2)
                self.assertEqual(len(run['held']['counts']), 3)
                self.assertIn('depth_m2', run['held'])
            self.assertEqual(set(report['runs']), {'mask','combined'})
            with self.assertRaises(ValueError):
                main([str(start),str(train),str(train)])
