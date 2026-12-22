"""M2.2 JSONL contract with a deterministic RGB-D device."""
import base64
import io
import json
import unittest

import numpy as np

from m21_server import serve
from m22_sensors import Sensors


class Device:
    t = 0.
    def encoders(self):
        return self.t, np.full(7, self.t)

    def images(self, name):
        return np.full((4, 4, 3), 80, np.uint8), np.ones((4, 4), np.float32)

    def calibration(self, q):
        pose = np.eye(4)
        pose[0, 3] = q[0]
        return pose, {name: (np.eye(3), pose.copy()) for name in ("top", "wrist")}


def query(sensor, *requests):
    output = io.StringIO()
    serve(sensor, map(json.dumps, requests), output, io.StringIO(), extensions=sensor.extensions())
    return list(map(json.loads, output.getvalue().splitlines()))


class SensorProtocol(unittest.TestCase):
    def test_raw_snapshot_and_closed_legacy_operations(self):
        sensor = Sensors(Device(), profile="ideal")
        snap, *rejected = query(sensor, {"op": "sense"}, {"op": "observe"},
                                {"op": "jog", "delta_rad": .01}, {"op": "sense", "seed": 1})
        self.assertEqual(rejected, [{"error": "invalid_request"}] * 3)
        for camera in ("top", "wrist"):
            rgb = snap[camera]["rgb"]
            self.assertEqual(rgb["shape"], [4, 4, 3])
            self.assertEqual(base64.b64decode(rgb["data"]), bytes([80]) * 48)
            depth = snap[camera]["depth_m"]
            self.assertEqual(np.frombuffer(base64.b64decode(depth["data"]), depth["dtype"]).tolist(), [1.] * 16)
        self.assertEqual(snap["encoder"]["joint_rad"], [0.] * 7)

    def test_profiles_share_noise_and_use_measured_fk(self):
        frames = {}
        for profile in ("ideal", "A", "B", "C"):
            sensor = Sensors(Device(), profile, 17)
            frames[profile], repeat = query(sensor, {"op": "sense"}, {"op": "sense"})
            self.assertEqual(frames[profile], repeat)
            self.assertEqual(frames[profile], query(Sensors(Device(), profile, 17), {"op": "sense"})[0])
        a, b = frames["A"], frames["B"]
        self.assertNotEqual(a["encoder"], frames["ideal"]["encoder"])
        self.assertEqual(a["encoder"], b["encoder"])
        self.assertEqual(a["wrist"]["world_T_camera"][0][3], a["encoder"]["joint_rad"][0])
        self.assertNotEqual(a["wrist"]["world_T_camera"], b["wrist"]["world_T_camera"])
        self.assertEqual(a["wrist"]["rgb"], b["wrist"]["rgb"])
        self.assertNotEqual(frames["C"], b)

    def test_command_ticks_update_encoder_between_camera_frames(self):
        device = Device()
        sensor = Sensors(device, "ideal")
        replies = []
        def move(request, rig, record):
            hook = sensor.wrap_record(record, replies.append)
            for i in range(101):
                device.t = i / 1000
                hook(device.t, [0.] * 7, [device.t] * 7)
            return {"ok": True}
        output = io.StringIO()
        serve(sensor, ['{"op":"move"}', '{"op":"sense"}'], output, io.StringIO(),
              extensions=dict(sensor.extensions(), move=move))
        self.assertEqual(len(replies), 101)
        self.assertEqual(replies[99]["encoder"]["time_s"], .099)
        self.assertEqual(replies[99]["top"]["time_s"], 0.)
        self.assertEqual(replies[100]["top"]["time_s"], .1)

    def test_fixed_mount_after_benchmark_reset(self):
        sensor = Sensors(Device(), "B", 17)
        def offset(frame):
            camera = np.array(frame["wrist"]["world_T_camera"])
            tcp = np.array(frame["encoder"]["world_T_tcp"])
            return camera[:3, 3] - tcp[:3, 3]
        first, = query(sensor, {"op": "sense"})
        sensor.reset_stream()
        second, = query(sensor, {"op": "sense"})
        np.testing.assert_allclose(offset(first), offset(second))
        self.assertNotEqual(first["encoder"], second["encoder"])

    def test_c_delivers_delayed_samples_with_missing_ticks(self):
        device = Device()
        sensor = Sensors(device, "C", 17)
        stamps = []
        for tick in range(51):
            device.t = tick / 1000
            packet, = query(sensor, {"op": "sense"})
            if tick == 0:
                self.assertEqual(packet, {})
            if "encoder" in packet:
                stamps.append(packet["encoder"]["time_s"])
        self.assertGreater(len(set(stamps)), 5)
        self.assertLess(len(set(stamps)), len(stamps))
        self.assertEqual(stamps, sorted(stamps))
