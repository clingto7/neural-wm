"""Public pipe tests. Only the evaluator can inspect the audit after EOF."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from target_client import TargetClient, decode_camera


@contextmanager
def session(*extra, version="m5.1"):
    with tempfile.TemporaryDirectory() as work:
        audit = Path(work) / "private"
        args = [
            sys.executable,
            "-Bu",
            "m5_station.py",
            "--version",
            version,
            "--panda",
            os.environ["M4_PANDA"],
            "--audit",
            str(audit),
            *extra,
        ]
        with subprocess.Popen(args, stdin=-1, stdout=-1, text=True) as proc:
            rows = []
            try:
                yield TargetClient(proc.stdout, proc.stdin), rows
            finally:
                proc.stdin.close()
                proc.stdout.read()
                if proc.wait(timeout=10):
                    raise RuntimeError("station failed")
                rows.extend(
                    json.loads(s)["lifecycle"]
                    for s in audit.read_text().splitlines()
                    if s.startswith('{"lifecycle"')
                )


@unittest.skipUnless(os.getenv("M4_PANDA"), "requires Panda")
class Protocol(unittest.TestCase):
    def test_versions(self):
        for version in ("m4.1", "m5.1"):
            with session(version=version) as (c, rows):
                if version == "m5.1":
                    self.assertEqual(c.call("capabilities")["version"], version)
                decode_camera(c.call("sense")["top"])
                self.assertEqual(
                    c.call("end_exploration", snapshot_sha256="a" * 64)["phase"], "development"
                )
            self.assertEqual(rows[0]["fixture"], version)
            self.assertEqual(rows[-1]["event"], "session_end")

    def test_unknown(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "audit"
            r = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "m5_station.py",
                    "--version",
                    "bad",
                    "--audit",
                    str(path),
                    "--panda",
                    os.environ["M4_PANDA"],
                ],
                capture_output=True,
                check=False,
            )
            self.assertEqual(r.returncode, 2)
            self.assertFalse(path.exists())

    def test_motion(self):
        import time

        with session("--profile", "ideal") as (c, _rows):
            obs = c.call("sense")
            q = obs["encoder"]["joint_rad"]

            def send(t, target, level="L0"):
                return c.call("trajectory", level=level, points=[{"frame": t, "target": target}])

            self.assertIn("error", send(10, [2.0] * 7))
            self.assertTrue(send(600, [q[0] + 0.15, *q[1:]])["ok"])
            time.sleep(0.09)
            mid = c.call("sense")
            self.assertGreater(mid["encoder"]["joint_rad"][0], q[0])
            self.assertLess(mid["frame"], 600)
            self.assertIn("error", send(1, q))
            self.assertGreater(send(420, q)["replaced"], 0)
            time.sleep(0.5)
            self.assertEqual(c.call("sense")["frame"], 420)
            self.assertEqual(c.call("sense")["frame"], 420)
            self.assertIn("error", send(700, [0.0] * 7, "L1"))
            self.assertIn("error", send(700, [1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0], "L1"))
            self.assertTrue(send(900, [0.0, -0.16, 0.19, 0.0, 0.99979998, 0.02, 0.0], "L1")["ok"])
            time.sleep(0.6)
            tcp = c.call("sense")["encoder"]["world_T_tcp"]
            self.assertAlmostEqual(tcp[0][3], 0.0, delta=0.002)
            self.assertAlmostEqual(tcp[1][0], 0.04, delta=0.01)

    def test_deadlines(self):
        import time

        with session("--budget-s", ".24") as (c, rows):
            first = c.call("sense")
            self.assertNotIn("goal", first)
            self.assertIn("error", c.call("observe"))
            self.assertIn("error", c.call("push"))
            c.call("end_exploration", snapshot_sha256="b" * 64)
            self.assertIn("error", c.call("sense"))
            binding = {
                "policy": "c" * 64,
                "weights": "none",
                "world": "empty",
                "tools": "json",
                "permissions": "L0",
                "feedback": "closed_loop",
            }
            self.assertEqual(c.call("deploy", **binding)["case"], 0)
            time.sleep(0.35)
            self.assertIn("error", c.call("sense"))
            self.assertIn("error", c.call("deploy", **dict(binding, policy="d" * 64)))
            self.assertEqual(c.call("deploy", **binding)["case"], 1)
        ends = [r for r in rows if r["event"] == "end_attempt"]
        self.assertEqual([r["reason"] for r in ends], ["timeout", "stream_closed"])
        self.assertEqual(ends[0]["frame"], 240)

    def test_targets(self):
        for mode in ("numeric", "image"):
            for task in ("pose", "region"):
                with (
                    self.subTest(mode=mode, task=task),
                    session("--mode", mode, "--task", task) as (c, _rows),
                ):
                    self.assertNotIn("goal", c.call("sense"))
                    brief = c.call("end_exploration", snapshot_sha256="a" * 64)["brief"]
                    self.assertEqual(brief["mode"], mode)
                    goals = []
                    for i in range(2):
                        c.call(
                            "deploy",
                            policy="b" * 64,
                            weights="none",
                            world="empty",
                            tools="json",
                            permissions="L0",
                            feedback="closed_loop",
                        )
                        packet = c.call("sense")
                        self.assertEqual(set(packet), {"frame", "encoder", "top", "wrist", "goal"})
                        goal = packet["goal"]
                        if mode == "numeric":
                            self.assertEqual(
                                set(goal),
                                {"center_m", "delta_yaw_rad" if task == "pose" else "half_width_m"},
                            )
                        else:
                            self.assertEqual(set(goal), {"camera", "rgb"})
                            self.assertEqual(goal["rgb"]["shape"], [160, 160, 3])
                        goals.append(goal)
                        c.call("end_attempt", reason="stopped")
                    self.assertNotEqual(*goals)

    def test_disconnect_and_invalid_replacement(self):
        import time

        with session("--profile", "ideal") as (c, rows):
            q = c.call("sense")["encoder"]["joint_rad"]
            chunk = [{"frame": 450, "target": q}, {"frame": 1000, "target": q}]
            self.assertTrue(c.call("trajectory", level="L0", points=chunk)["ok"])
            self.assertIn(
                "error",
                c.call(
                    "trajectory",
                    level="L0",
                    points=[{"frame": 100, "target": q}, {"frame": 101, "target": [99] * 7}],
                ),
            )
            time.sleep(0.12)
            running = c.call("sense")
            self.assertGreater(running["frame"], 100)
            self.assertLess(running["frame"], 1000)
        end = next(row for row in rows if row["event"] == "end_exploration")
        self.assertEqual(end["reason"], "stream_closed")
        self.assertLess(end["frame"], 1000)
