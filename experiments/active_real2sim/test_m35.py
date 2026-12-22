import json
import unittest
from unittest.mock import patch

import numpy as np

from m32 import initialize, snapshot
from m34 import motions
from m35 import compare


def starts():
    world = dict(version='m31-rgbd-2', origin_m=[0, 0, 0],
                 boxes_m=[[-.04, -.04, 0, .04, .04, .04]])
    return [snapshot(world, initialize(world, mass=.2, opened=['table_friction'],
                     values={'table_friction': mu})) for mu in (.1, 2.)]


class Protocol(unittest.TestCase):
    def test_same_probe_distinguishes_friction_only_when_reaching_object(self):
        models = starts()
        poses = [np.eye(3), np.eye(3)]
        commands = motions(False, [0., .05])
        self.assertGreater(compare(models, poses, commands)['peak_mask_xor_cells'], 0)
        for command in commands:
            for waypoint in command['waypoints']:
                waypoint['target'][2] = .25
        self.assertEqual(compare(models, poses, commands)['peak_mask_xor_cells'], 0)

    def test_decision_and_shared_evidence_follow_each_start(self):
        from m35 import advance
        models = starts()
        poses = [np.eye(3), np.eye(3)]
        lines = ['{}\n']*4
        decision = dict(command=motions(False, [0., .05]), reason='probe friction',
                        previous_diagnostic_digest='initial')

        def fit(model, pose, replies):
            self.assertEqual(lines, replies)
            loss = model['belief']['values']['table_friction']**2
            return model, pose, dict(before_loss=loss, selected_loss=loss, status='weak',
                                     frames=[0, 1], times_s=[0., .1], encoder_indices=[0, 10],
                                     segment_sha256='fixture', torch='fixture')

        with patch('m34.calibrate', side_effect=fit):
            selected, ends, diag = advance(models, poses, lines, decision)
        self.assertEqual(selected, models)
        np.testing.assert_equal(ends, poses)
        self.assertEqual(diag['decision'], decision)
        self.assertEqual([b['residuals']['selected'] for b in diag['branches']], [.1**2, 4.])
        self.assertAlmostEqual(diag['branches'][1]['sensitivity']['table_friction'], 4., places=3)
        json.dumps(diag, allow_nan=False)
