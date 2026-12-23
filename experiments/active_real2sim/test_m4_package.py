"""One-way process isolation and frozen identity at the public station boundary."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from m4_package import deploy, freeze


class Client:
    def __init__(self):
        self.calls = []

    def call(self, op, **args):
        self.calls.append((op, args))
        if op == "deploy":
            return dict(phase="deployment", attempt=1)
        if op == "sense":
            return dict(encoder=dict(time_s=.01, joint_rad=[0.]*7), image="x"*300000)
        if op == "trajectory":
            return dict(samples={})
        if op == "end_attempt":
            return dict(phase="rework")
        raise AssertionError(op)


class PackageTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        d = Path(directory.name)
        self.src, self.archive = d/"src", d/"example.zip"
        shutil.copytree(Path(__file__).parent/"m4_example", self.src)
        self.client = Client()

    def run_policy(self, code, timeout=1.):
        (self.src/"policy.py").write_text(code)
        tag = freeze(self.src, self.archive)
        deploy(self.client, self.archive, tag, {}, timeout_s=timeout)

    def test_paired_frozen_deploy(self):
        tag = freeze(self.src, self.archive)
        self.assertEqual(tag, freeze(self.src, self.src.parent/"copy.zip"))
        (self.src/"policy.py").write_text("raise AssertionError()")
        records = []
        for _ in range(2):
            self.assertEqual(deploy(self.client, self.archive, tag, {}, record=records.append),
                             {"phase":"rework"})
        self.assertEqual(self.client.calls[:4], self.client.calls[4:])
        self.assertEqual(self.client.calls[0][1]["policy"], tag)
        self.assertEqual([r["action"]["op"] for r in records], ["trajectory", "end_attempt"]*2)

    def test_modified_bytes_rejected_before_deployment(self):
        tag = freeze(self.src, self.archive)
        with self.archive.open("ab") as out:
            out.write(b"more")
        with self.assertRaisesRegex(ValueError, "digest"):
            deploy(self.client, self.archive, tag, {})
        self.assertFalse(self.client.calls)

    def test_symlinks_rejected(self):
        (self.src/"weights").symlink_to(self.src/"policy.py")
        with self.assertRaises(ValueError):
            freeze(self.src, self.archive)

    def test_require_pins(self):
        config = self.src/"policy.json"
        cfg = json.loads(config.read_text())
        cfg["dependencies"] = {"numpy":"fake"}
        config.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "version"):
            freeze(self.src, self.archive)

    def test_missing_agent_metadata(self):
        config = self.src/"policy.json"
        cfg = json.loads(config.read_text())
        cfg["agent"] = {"model":"x"}
        config.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "agent"):
            freeze(self.src, self.archive)

    def test_permissions(self):
        with self.assertRaisesRegex(ValueError, "control"):
            self.run_policy("""input()
print('{"op":"trajectory","level":"L1"}')""")
        self.assertEqual(self.client.calls[-1], ("end_attempt", {"reason":"aborted"}))
        self.assertNotIn("trajectory", [op for op, _ in self.client.calls])

    def test_deadline_even_when_child_does_not_read(self):
        with self.assertRaises(TimeoutError):
            self.run_policy("import time; time.sleep(20)", .06)
        self.assertEqual(self.client.calls[-1], ("end_attempt", {"reason":"aborted"}))
