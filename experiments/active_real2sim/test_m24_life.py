import io
import json
import unittest

from m21_server import serve
from m24_life import Lifecycle
from station import Station


class Device:
    """One pixel camera, one millisecond ticks, scripted hardware incidents."""
    tick = 0
    marker = None
    incident = None
    visible = True

    def snapshot(self):
        return {"top": {"time_s": self.tick / 1000, "pixel": self.marker,
                        "object_visible": self.visible}}

    def reset(self, xy, task):
        self.marker = task
        self.tick = 0

    def motion(self, request, rig, record):
        for _ in range(3):
            self.tick += 1
            record(self.tick / 1000, [], [])
        return {"ok": True}


class ProtocolTest(unittest.TestCase):
    def start(self, task="pose", protocol="main"):
        self.device = Device()
        self.events = []
        self.life = Lifecycle(Station(self.device, self.device.motion), self.device.reset,
                              lambda: self.device.incident, self.events.append,
                              task=task, protocol=protocol)

    def call(self, op, **fields):
        output = io.StringIO()
        serve(self.device, [json.dumps(dict(op=op, **fields))], output, io.StringIO(),
              extensions=self.life.extensions())
        return json.loads(output.getvalue())

    def test_goal_reveal(self):
        for task in ("pose", "region"):
            self.start(task)
            self.assertIsNone(self.call("sense")["top"]["pixel"])
            self.assertEqual(self.call("end_exploration")["task"], task)
            self.assertEqual(self.call("sense")["top"]["pixel"], task)

    def test_matched_retry_and_frozen_deployment(self):
        starts = []
        binding = dict(policy="code1", weights="w1", world="belief1",
                       tools="controller1", permissions="profile1", feedback="closed_loop")
        for _ in range(2):
            self.start()
            self.call("end_exploration")
            self.assertIn("error", self.call("deploy", **binding))
            self.call("sense")
            self.assertEqual(self.call("deploy", **binding)["attempt"], 1)
            self.assertIn("error", self.call("deploy", **binding))
            self.call("trajectory")
            self.call("trajectory")
            self.assertEqual(self.call("sense")["top"]["time_s"], .006)
            self.call("end_attempt", reason="stopped")
            self.assertIn("error", self.call("trajectory"))
            self.assertIn("error", self.call("deploy", **binding))
            self.call("sense")
            self.assertEqual(self.call("deploy", **dict(binding, policy="code2"))["attempt"], 2)
            starts.append([e["xy_m"] for e in self.events if e["event"] == "reset"])
        self.assertEqual(starts[0], starts[1])
        self.assertNotEqual(*starts[0])

    def test_loss_stop_drop_and_safety(self):
        self.start()
        self.device.visible = False
        self.call("trajectory")
        self.assertFalse(self.call("sense")["top"]["object_visible"])
        self.assertEqual(self.call("end_exploration")["phase"], "development")
        for reason, phase in (("drop", "development"), ("safety", "terminated")):
            self.start()
            self.device.incident = reason
            self.assertEqual(self.call("trajectory")["phase"], phase)
            self.assertIn("error", self.call("trajectory"))
            self.assertIn(reason, [e.get("reason") for e in self.events])

    def test_auxiliary_discloses_task_and_labels_all_records(self):
        self.start("region", "auxiliary")
        self.assertEqual(self.call("sense")["task"], "region")
        self.call("end_exploration")
        self.assertTrue(all(e["protocol"] == "auxiliary" for e in self.events))

    def test_legacy_and_reset_operations_are_closed(self):
        self.start()
        for op in ("observe", "jog", "reset", "score"):
            self.assertEqual(self.call(op), {"error": "invalid_request"})
