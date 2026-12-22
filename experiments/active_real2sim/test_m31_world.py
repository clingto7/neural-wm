import base64
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


def packet(array):
    return dict(shape=list(array.shape), dtype=array.dtype.str,
                data=base64.b64encode(array.tobytes()).decode())


def camera(shift):
    depth = np.ones((32, 32), '<f4')
    depth[10:20, 10-shift:20-shift] = .96
    pose = np.diag([1., -1., -1., 1.])
    pose[:3, 3] = [shift * .0096, 0, 1]
    return dict(rgb=packet(np.zeros((32, 32, 3), 'u1')), depth_m=packet(depth),
                time_s=1., K=[[100, 0, 16], [0, 100, 16], [0, 0, 1]],
                world_T_camera=pose.tolist())


class PublicWorld(unittest.TestCase):
    def run_world(self, reply):
        from m31_world import build
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            log = path / 'public.jsonl'
            log.write_text(json.dumps({'error': 'invalid'}) + '\n' + json.dumps(reply))
            return build(log, path / 'out')

    def test_registered_metric_solid_from_trajectory(self):
        result = self.run_world({'ok': True, 'samples': {
            'top': [camera(0)], 'wrist': [camera(3)], 'encoder': []}})
        np.testing.assert_allclose(result['origin_m'], [-.0144, .0144, 0], atol=.01)
        self.assertAlmostEqual(max(b[5] for b in result['boxes_m']), .04, places=4)

    def test_sense_rejects_foreground_at_disagreeing_depths(self):
        wrist = camera(0)
        data = np.ones((32,32), '<f4')
        data[10:20,10:20] = .90
        wrist['depth_m'] = packet(data)
        with self.assertRaisesRegex(ValueError, 'jointly visible'):
            self.run_world({'top': camera(0), 'wrist': wrist, 'encoder': {}})

    def test_equal_tabletop_candidates_are_ambiguous(self):
        frame = camera(0)
        data = np.ones((32,32), '<f4')
        data[4:12,4:12] = .96
        data[20:28,20:28] = .96
        frame['depth_m'] = packet(data)
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            self.run_world({'top': frame, 'wrist': frame})

    def test_occluded_edge_grows_from_shared_surface(self):
        top = camera(0)
        data = np.ones((32,32), '<f4')
        data[10:20,10:20] = .96
        data[16:22,8:22] = .7
        top['depth_m'] = packet(data)
        result = self.run_world({'top': top, 'wrist': camera(0)})
        self.assertGreater(result['recovered_cells'], 12)
        self.assertLess(result['min_y_m'], result['intersection_min_y_m']-.018)


class OperatorReconstruction(unittest.TestCase):
    def test_artifacts_for_each_observation_stay_separate(self):
        from m31_operator import Reconstruction
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = Reconstruction(root)
            state = {"top": camera(0), "wrist": camera(3)}
            first = run(state)
            second = run(state)
            self.assertEqual(first["version"], 1)
            self.assertEqual(second["version"], 2)
            self.assertTrue((root/"1"/"world.xml").is_file())
            self.assertNotIn(directory, str(first))
