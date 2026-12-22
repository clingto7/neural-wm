import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from test_m31_world import camera


def sweep(height=.03):
    def sample(i):
        pose = np.eye(4)
        pose[:3, 3] = [-.07 + .003*i, .007, height]
        return dict(time_s=i/100, world_T_tcp=pose.tolist())

    def frame(i):
        return dict(camera(0), time_s=i/100)

    def motion(start, end):
        return dict(ok=True, samples=dict(encoder=[sample(i) for i in range(start, end+1)],
                                          top=[frame(end)], wrist=[]))
    return [dict(encoder=sample(0), top=frame(0)), motion(1, 10), motion(11, 20),
            dict(encoder=sample(20), top=frame(20))]


class PublicSweep(unittest.TestCase):
    def clip(self, height=.03):
        from m33 import load_clip
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'public.jsonl'
            path.write_text('\n'.join(map(json.dumps, sweep(height))))
            return load_clip(path)

    def test_sense_and_both_motion_segments_share_acquisition_clock(self):
        clip = self.clip()
        np.testing.assert_allclose(clip['tcp'][:, 0], np.linspace(-.07, -.01, 21))
        self.assertEqual(clip['indices'].tolist(), [0, 10, 20])

    def test_silhouette_gradient_and_lifted_tool(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        from m33 import clip_loss
        from m32 import initialize
        world = dict(boxes_m=[[-.05,-.04,0,.03,.05,.04]], origin_m=[0,0,0])
        belief = initialize(world, mass=.2, opened=['table_friction'])
        clip = self.clip()

        def run(mu, data):
            return clip_loss(world, data, dict(belief['values'], table_friction=mu))

        mu = torch.tensor(.5, dtype=torch.float64, requires_grad=True)
        loss, transforms = run(mu, clip)
        grad, = torch.autograd.grad(loss, mu)
        step = 1e-5
        fd = (run(mu+step, clip)[0]-run(mu-step, clip)[0])/(2*step)
        self.assertGreater(abs(float(grad)), 1e-5)
        self.assertAlmostEqual(float(grad), fd.item(), delta=abs(fd.item())*.01)
        self.assertGreater(transforms[-1,0,2].item(), .001)
        lifted, poses = run(mu, self.clip(.25))
        self.assertLess(float(torch.autograd.grad(lifted, mu)[0].abs()), 1e-8)
        np.testing.assert_allclose(poses.detach(), np.tile(np.eye(3), (3,1,1)), atol=1e-8)

    def test_cli_fits_then_scores_a_frozen_snapshot(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        from m33_demo import main
        from m32 import initialize, snapshot
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            train, held, start, frozen = [root/name for name in ('train','held','start','frozen')]
            world = dict(version='m31-rgbd-2', boxes_m=[[-.05,-.04,0,.03,.05,.04]],
                         origin_m=[0,0,0])
            start.write_text(json.dumps(snapshot(world, initialize(world, mass=.2, opened=['table_friction']))))
            train.write_text('\n'.join(map(json.dumps, sweep())))
            main(['fit', str(start), str(train), str(frozen), '--steps', '1'])
            saved = frozen.read_bytes()
            fit = json.loads(saved)['m33']
            self.assertLess(fit['after'], fit['before'])
            held.write_text('\n'.join(map(json.dumps, sweep(.25))))
            result = main(['score', str(frozen), str(held)])
            self.assertEqual(len(result['transforms']), 3)
            self.assertEqual(saved, frozen.read_bytes())
