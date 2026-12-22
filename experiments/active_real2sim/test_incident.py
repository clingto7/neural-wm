"""Public lifecycle replay at interruption and delayed sensor epoch boundaries."""
import io
import json
import unittest

from m21_server import serve
from m22_sensors import Sensors
from m24_life import Lifecycle
from station import Station
from test_m22_sensors import Device


class IncidentTest(unittest.TestCase):
    def start(self, profile, reason):
        self.device = Device()
        sensors = Sensors(self.device, profile, 17, ready_at_reset=True)
        self.events = []

        def reset(xy, task):
            self.device.t = 0.
            sensors.reset_stream()

        def move(request, rig, record):
            for tick in range(1, 201):
                rig.t = tick / 1000
                record(rig.t, [999.] * 7, [999.] * 7)
            return {"ok": True}

        def incident():
            if self.device.t == .1:
                return reason

        self.life = Lifecycle(Station(sensors, move), reset, incident, self.events.append)

    def call(self, op, **fields):
        output, audit = io.StringIO(), io.StringIO()
        serve(self.device, [json.dumps(dict(op=op, **fields))], output, audit,
              extensions=self.life.extensions())
        reply = json.loads(output.getvalue())
        self.assertEqual(json.loads(audit.getvalue().splitlines()[-1])["data"], reply)
        return reply

    def deploy(self, attempt):
        result = self.call("deploy", policy="p", weights="none", tools="t", world="w",
                           feedback="closed_loop", permissions="read-move")
        self.assertEqual(result["attempt"], attempt)

    def test_interrupted_motion_retains_only_public_samples(self):
        for reason in ("timeout", "drop", "safety"):
            for deployed in (False, True):
                with self.subTest(reason=reason, deployed=deployed):
                    self.start("ideal", reason)
                    if deployed:
                        self.call("end_exploration")
                        self.call("sense")
                        self.deploy(1)
                    result = self.call("trajectory")
                    phase = "terminated" if reason == "safety" else (
                        "rework" if deployed else "development")
                    self.assertEqual(result["phase"], phase)
                    keys = {"phase", "samples"}
                    if phase == "development":
                        keys.add("task")
                        self.assertEqual(self.device.t, 0.)
                    self.assertEqual(set(result), keys)
                    samples = result["samples"]
                    self.assertEqual(set(samples), {"top", "wrist", "encoder"})
                    self.assertEqual([p["time_s"] for p in samples["encoder"]],
                                     [i / 100 for i in range(11)])
                    self.assertEqual(samples["encoder"][-1]["joint_rad"], [.1] * 7)
                    for key in ("top", "wrist"):
                        self.assertEqual([p["time_s"] for p in samples[key]], [0., .1])
                    self.assertIn(reason, [e.get("reason") for e in self.events])

    def test_c_ready_at_start_reset_and_retry_then_delayed(self):
        self.start("C", "timeout")
        initial = self.call("sense")
        self.assertEqual(set(initial), {"top", "wrist", "encoder"})
        self.assertEqual(initial, self.call("sense"))
        self.call("end_exploration")
        first = self.call("sense")
        self.assertNotEqual(initial, first)
        self.deploy(1)
        result = self.call("trajectory")
        self.assertEqual(result["phase"], "rework")
        samples = result["samples"]
        self.assertEqual(samples["top"], [first["top"]])
        self.assertGreater(len(samples["encoder"]), 1)
        self.assertLess(samples["encoder"][-1]["time_s"], .098)
        retry = self.call("sense")
        self.assertNotEqual(first, retry)
        self.assertEqual(retry, self.call("sense"))
        self.assertEqual(self.device.t, 0.)
        self.deploy(2)
