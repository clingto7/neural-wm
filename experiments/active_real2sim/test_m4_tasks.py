"""Exercise M4 through public JSONL only; examine server events after the fact."""
import io
import json
import unittest

from m21_server import serve
from m4_tasks import TaskSession
from station import Station
from test_m24_life import Device

END = dict(op="end_exploration", snapshot_sha256="b"*64)
SENSE = dict(op="sense")
ERROR = dict(error="invalid_request")


def run(requests, task="pose", incident=None, **options):
    device = Device()
    events = []
    session = TaskSession(Station(device, device.motion), device.reset, lambda: incident,
                          events.append, task=task, seed=11, **options)
    output = io.StringIO()
    serve(device, map(json.dumps, requests), output, io.StringIO(), extensions=session.extensions())
    return list(map(json.loads, output.getvalue().splitlines())), events


class RevealTest(unittest.TestCase):
    def test_blind_then_example(self):
        starts = []
        for task in ("pose", "region"):
            replies, events = run([SENSE, dict(op="deploy"), dict(op="end_exploration"),
                                   END, SENSE, END], task)
            starts.append(replies[0])
            self.assertIsNone(replies[0]["top"]["pixel"])
            self.assertEqual(replies[1:3] + replies[4:], [ERROR]*4)
            self.assertEqual(replies[3]["task"], task)
            self.assertEqual(set(replies[3]), {"phase", "task", "brief"})
            self.assertIn("start", replies[3]["brief"]["example"])
            self.assertEqual([r["event"] for r in events],
                             ["session", "end_exploration", "snapshot", "task_reveal"])
            self.assertEqual(events[2]["sha256"], END["snapshot_sha256"])
        self.assertEqual(*starts)

    def test_incident_hides_task_until_receipt(self):
        for reason in ("timeout", "drop"):
            replies, _ = run([dict(op="trajectory"), SENSE, END], incident=reason)
            self.assertEqual(replies[0]["phase"], "snapshot_pending")
            self.assertNotIn("task", replies[0])
            self.assertEqual(replies[1], ERROR)
            self.assertEqual(replies[2]["task"], "pose")
