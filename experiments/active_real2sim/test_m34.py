import io
import json
import unittest

from m32 import initialize, snapshot


def start():
    world = dict(version='m31-rgbd-2', origin_m=[0, 0, 0],
                 boxes_m=[[-.05, -.04, 0, .03, .05, .04]])
    return snapshot(world, initialize(world, mass=.2, opened=['table_friction']))


class Protocol(unittest.TestCase):
    def test_refused_motion_preserves_estimate_and_stops(self):
        from m34 import interact
        requests = io.StringIO()
        saved = interact(start(), io.StringIO('{"encoder":{},"top":{}}\n{"ok":false}\n'), requests)
        self.assertEqual(saved['final'], start())
        self.assertEqual([json.loads(s)['op'] for s in requests.getvalue().splitlines()],
                         ['sense', 'trajectory'])
        self.assertEqual(saved['history'][0]['status'], 'invalid')

    def test_continuous_replies_report_missing_geometry_measurements(self):
        from m34 import interact
        replies = io.StringIO('{}\n'*7)
        saved = interact(start(), replies)
        self.assertEqual(saved['final'], start())
        self.assertEqual(saved['history'][0]['status'], 'invalid')
        self.assertEqual(replies.tell(), 3)

    def test_two_live_sweeps_choose_second_aim_from_updated_pose(self):
        try:
            import torch
        except ImportError:
            self.skipTest('tensor replay requires torch')
        from m34 import interact
        from test_m33 import sweep
        first = sweep()
        second = sweep()
        for reply in second:
            for packets in reply.get('samples', {}).values():
                for packet in packets:
                    packet['time_s'] += .2
            for key in ('encoder', 'top'):
                if key in reply:
                    reply[key]['time_s'] += .2
        requests = io.StringIO()
        result = interact(start(), io.StringIO('\n'.join(map(json.dumps, first+second[1:]))), requests)
        a,b = result['history']
        self.assertEqual(len(requests.getvalue().splitlines()), 7)
        self.assertEqual(a['status'], 'updated')
        self.assertEqual(b['before'], a['after'])
        self.assertEqual(b['start_pose'], a['end_pose'])
        self.assertEqual(b['commands'][1]['waypoints'][0]['target'][:2], b['aim_xy_m'])
        self.assertGreater(b['aim_xy_m'][0], .001)
        self.assertIn(b['status'], ('updated', 'weak'))
        from pathlib import Path
        import tempfile
        from m34_demo import score
        with tempfile.TemporaryDirectory() as d:
            held = Path(d)/'held'
            held.write_text('\n'.join(map(json.dumps, sweep(.25))))
            frozen = json.dumps(result)
            comparison = score(result, held)
            self.assertEqual(len(comparison['initial']['predicted_se2']), 3)
            self.assertEqual(comparison['final']['model_sha256'], result['model_sha256'])
            self.assertEqual(json.dumps(result), frozen)

    def test_lifted_tool_keeps_prior_and_changes_next_live_aim(self):
        try:
            import torch
        except ImportError:
            self.skipTest('tensor replay requires torch')
        from m34 import interact
        from test_m33 import sweep
        aims = []
        for height in (.03, .25):
            lines = [*sweep(height), {'error': 'budget_exhausted'}]
            out = io.StringIO()
            result = interact(start(), io.StringIO('\n'.join(map(json.dumps, lines))), out)
            a, b = result['history']
            self.assertEqual(b['status'], 'invalid')
            self.assertEqual(result['final'], a['after'])
            aims.append(json.loads(out.getvalue().splitlines()[-1])['waypoints'][0]['target'])
        self.assertEqual(a['status'], 'weak')
        self.assertEqual(result['final'], start())
        self.assertGreater(abs(aims[0][1] - aims[1][1]), 1e-6)
