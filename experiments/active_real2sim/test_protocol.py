"""Lightweight tests, requiring NumPy only."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import numpy as np
from protocol import DEV, START, STEPS, SIZE, FRAMES, Motion, commands, Episode, load_episode


class TestProtocol(unittest.TestCase):
    def setUp(self):
        u = commands(START, DEV["offset"])
        self.motion = Motion(np.arange(STEPS+1), u, np.vstack([START, u]),
                             np.zeros((STEPS+1, 2)))

    def test_command(self):
        u = self.motion.command
        np.testing.assert_allclose(u[95], DEV["offset"][:2])
        np.testing.assert_array_equal(u[96:], np.tile(u[95], (STEPS-96, 1)))
        for action in [(0, 0, 0), (0, 0, STEPS+1), (np.nan, 0, 1)]:
            with self.assertRaises(ValueError):
                commands(START, action)

    def test_corruption(self):
        m = self.motion
        for changes in (dict(tick=m.tick[::-1]), dict(xy=m.xy[1:]),
                        dict(velocity=m.velocity+np.nan)):
            with self.assertRaises(ValueError):
                replace(m, **changes)

    def test_archive(self):
        rgb = np.zeros((len(FRAMES), SIZE, SIZE, 3), dtype=np.uint8)
        episode = Episode(self.motion, rgb, np.eye(3), np.eye(4))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "episode.npz"
            episode.save(path)
            with self.assertRaises(FileExistsError):
                episode.save(path)
            np.testing.assert_array_equal(load_episode(path).motion.xy, self.motion.xy)
            with np.load(path) as data:
                self.assertEqual(set(data.files), {"version", "hz", "tick", "command", "xy",
                    "velocity", "frame_tick", "rgb", "K", "camera_to_world"})
                corrupted = dict(data)
            corrupted["frame_tick"] += 1
            np.savez(path, **corrupted)
            with self.assertRaises(ValueError):
                load_episode(path)
