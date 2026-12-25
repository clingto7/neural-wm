"""Public pipe tests. Only the evaluator can inspect the audit after EOF."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from target_client import TargetClient, decode_camera


@contextmanager
def session(*extra, version="m5.1"):
    with tempfile.TemporaryDirectory() as work:
        audit = Path(work)/"private"
        args = [sys.executable, "-Bu", "m5_station.py", "--version", version,
                "--panda", os.environ["M4_PANDA"], "--audit", str(audit), *extra]
        with subprocess.Popen(args, stdin=-1, stdout=-1, text=True) as proc:
            rows = []
            try:
                yield TargetClient(proc.stdout, proc.stdin), rows
            finally:
                proc.stdin.close()
                proc.stdout.read()
                if proc.wait(timeout=10):
                    raise RuntimeError("station failed")
                rows.extend(json.loads(s)["lifecycle"] for s in audit.read_text().splitlines()
                            if s.startswith('{"lifecycle"'))


@unittest.skipUnless(os.getenv("M4_PANDA"), "requires Panda")
class Protocol(unittest.TestCase):
    def test_versions(self):
        for version in ("m4.1", "m5.1"):
            with session(version=version) as (c, rows):
                if version == "m5.1":
                    self.assertEqual(c.call("capabilities")["version"], version)
                decode_camera(c.call("sense")["top"])
                self.assertEqual(c.call("end_exploration", snapshot_sha256="a"*64)["phase"],
                                 "development")
            self.assertEqual(rows[0]["fixture"], version)
            self.assertEqual(rows[-1]["event"], "session_end")

    def test_unknown(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"audit"
            r = subprocess.run([sys.executable, "-B", "m5_station.py", "--version", "bad",
                                "--audit", str(path), "--panda", os.environ["M4_PANDA"]],
                               capture_output=True)
            self.assertEqual(r.returncode, 2)
            self.assertFalse(path.exists())
