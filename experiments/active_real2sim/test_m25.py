import io
import unittest

from m25 import Session


class ProgrammableClient(unittest.TestCase):
    def test_failed_probe_prevents_any_public_request_or_program(self):
        requests = io.StringIO()
        runs = []
        session = Session(lambda: False, runs.append, io.StringIO(), requests, lambda *args: None)
        with self.assertRaises(RuntimeError):
            session.step("print(1)")
        self.assertEqual((requests.getvalue(), runs), ("", []))

    def test_two_revisions_observe_and_move_on_one_stream(self):
        requests = io.StringIO()
        replies = io.StringIO('{"encoder":{"time_s":0}}\n{"ok":true}\n'
                              '{"encoder":{"time_s":0.1}}\n{"ok":true}\n')
        snapshots = []
        events = []
        def run(code, frame):
            snapshots.append((code, frame["encoder"]["time_s"]))
            return '{"op":"trajectory","level":"L1","waypoints":[{"steps":100,"target":[0,0,0.2]}]}'
        session = Session(lambda: True, run, replies, requests, lambda *event: events.append(event))
        for code in ("first", "revised"):
            session.step(code)
        self.assertEqual(snapshots, [("first", 0), ("revised", 0.1)])
        self.assertEqual(requests.getvalue().count('"trajectory"'), 2)
        self.assertIn(("code", "revised"), events)

    def test_program_cannot_forward_an_unapproved_operation(self):
        requests = io.StringIO()
        session = Session(lambda: True, lambda *_: '{"op":"reset"}',
                          io.StringIO('{}\n'), requests, lambda *_: None)
        with self.assertRaises(ValueError):
            session.step("bad")
        self.assertNotIn("reset", requests.getvalue())

    def test_program_can_report_measurements_without_advancing_target(self):
        requests = io.StringIO()
        session = Session(lambda: True, lambda *_: '{"op":"sense","note":"centroid u=43"}',
                          io.StringIO('{}\n'), requests, lambda *_: None)
        self.assertEqual(session.step("measure")["note"], "centroid u=43")
        self.assertEqual(requests.getvalue().splitlines(), ['{"op": "sense"}'])

    def test_long_trajectory_is_rejected_before_target_receives_motion(self):
        requests = io.StringIO()
        command = '{"op":"trajectory","level":"L1","waypoints":[{"steps":1001,"target":[0,0,0.2]}]}'
        session = Session(lambda: True, lambda *_: command, io.StringIO('{}\n'),
                          requests, lambda *_: None)
        with self.assertRaises(ValueError):
            session.step("oversize")
        self.assertEqual(requests.getvalue().splitlines(), ['{"op": "sense"}'])
