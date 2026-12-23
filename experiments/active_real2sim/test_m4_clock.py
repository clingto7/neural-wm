"""Interactive tests over real Unix streams, including waits with no requests."""
import io
import json
import socket
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from m22_sensors import Sensors
from m23_trajectory import Trajectories
from m24_life import Lifecycle
from m24_life_demo import example
from m4_clock import serve_realtime
from station import Station
from test_m22_sensors import Device
from test_m23_trajectory import Plant, move


class Rig(Plant, Device):
    dt = .001

    def at_rest(self):
        return True


class ClockTest(unittest.TestCase):
    def setUp(self):
        self.rig = Rig()
        self.client, target = socket.socketpair()
        self.client.settimeout(3)
        self.stream = self.client.makefile("rb")
        sensors = Sensors(self.rig, "ideal")
        control = Trajectories(self.rig, .4)
        self.events = []
        self.reason = None

        def reset(xy, task):
            self.rig.t = 0.
            sensors.reset_stream()

        def incident():
            return self.reason or (None if control.fits(1) else "timeout")

        life = Lifecycle(Station(sensors, control.settled), reset, incident, self.events.append)
        pool = ThreadPoolExecutor(1)
        self.addCleanup(pool.shutdown)
        self.addCleanup(target.close)
        self.worker = pool.submit(serve_realtime, self.rig, target, target, io.StringIO(), life, control)
        self.addCleanup(self.worker.result, 3)
        self.addCleanup(self.client.close)
        self.addCleanup(self.stream.close)

    def call(self, cmd):
        self.client.sendall((json.dumps(cmd)+"\n").encode())
        return json.loads(self.stream.readline())

    def deploy(self):
        for cmd in list(example())[:4]:
            result = self.call(cmd)
        self.assertEqual(result["phase"], "deployment")

    def test_partial_input_does_not_stop_clock(self):
        self.deploy()
        self.client.sendall(b'{"op":')
        time.sleep(.14)
        self.client.sendall(b'"sense"}\n')
        frame = json.loads(self.stream.readline())
        self.assertGreaterEqual(frame["top"]["time_s"], .1)
        self.assertGreaterEqual(frame["encoder"]["time_s"], .12)
        self.assertTrue(any(r["event"] == "hold" for r in self.events))
        self.call(dict(op="end_attempt", reason="stopped"))
        clock = next(r for r in self.events if r["event"] == "clock")
        self.assertLess(abs(clock["drift_s"]), .05)

    def test_exploration_pauses_and_charges_settling(self):
        result = self.call(move("L0", 10, [0.]*7))
        self.assertAlmostEqual(result["elapsed_target_s"], .11)
        before = self.call(dict(op="sense"))
        time.sleep(.04)
        self.assertEqual(before, self.call(dict(op="sense")))

    def test_timeout_without_request(self):
        self.deploy()
        time.sleep(.55)
        self.assertAlmostEqual(self.rig.t, .4)
        self.assertEqual([r["reason"] for r in self.events if r["event"] == "end_attempt"], ["timeout"])
        self.assertIn("error", self.call(move("L0", 1, [0.]*7)))

    def test_safety_while_holding(self):
        self.deploy()
        self.reason = "safety"
        time.sleep(.03)
        self.assertIn("error", self.call(dict(op="sense")))
        self.assertIn("safety", [r.get("reason") for r in self.events])

    def test_disconnect_interrupts_motion(self):
        self.deploy()
        self.client.sendall((json.dumps(move("L0", 300, [.1]*7))+"\n").encode())
        time.sleep(.05)
        self.client.shutdown(socket.SHUT_WR)
        self.worker.result(1)
        self.assertLess(self.rig.t, .3)
        self.assertIn("stream_closed", [r.get("reason") for r in self.events])
