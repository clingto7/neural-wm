import json
import os
import tempfile
import unittest
from pathlib import Path

import m51_blind as blind
import m51_heldout as held


class Blind(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ["D"])
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.suite = self.root / "suite"
        self.suite.write_bytes(held.seal())
        self.policy = self.root / "policy.py"
        self.out = self.root / "result"

    def run_blind(self, pin):
        return blind.evaluate(self.suite, self.policy, pin, Path(os.environ["M4_PANDA"]), self.out)

    def test_binding_precedes_any_execution(self):
        pin = blind.freeze(self.suite, self.policy)
        with self.assertRaises(FileExistsError):
            blind.freeze(self.suite, self.policy)
        original = self.policy.read_bytes()
        for suite, code in [(held.seal(), original + b"# changed"),
                            (held.seal() + b" ", original)]:
            self.suite.write_bytes(suite)
            self.policy.write_bytes(code)
            with self.assertRaises(ValueError):
                self.run_blind(pin)
            self.assertFalse(self.out.exists())
        with self.assertRaises(ValueError):
            blind.freeze(self.suite, self.root / "other")

    def test_isolated_preview_then_measured_replay(self):
        pin = blind.freeze(self.suite, self.policy)
        with self.assertRaises(ValueError):
            self.run_blind("0" * 64)
        self.assertFalse(self.out.exists())
        blind.main(["run", str(self.suite), str(self.policy), pin, os.environ["M4_PANDA"], str(self.out)])
        audit = json.loads((self.out / "private.json").read_bytes())
        self.assertEqual(audit["binding"], pin)
        self.assertEqual(len(audit["preview"]), 8)
        self.assertEqual(len(audit["motion"]), 8)
        self.assertEqual([r["samples"] for r in audit["preview"]], [0] * 8)
        self.assertEqual([r["samples"] for r in audit["motion"]],
                         [280, 280, 330, 280, 280, 380, 280, 150])
        self.assertEqual([r["status"] for r in audit["rows"]],
                         ["contact"] * 6 + ["no_contact", "failed"])
        self.assertEqual(audit["preview"][0]["delta_xy_m"], [0, 0])
        self.assertEqual(audit["probes"], ["suite", "future", "score"])
