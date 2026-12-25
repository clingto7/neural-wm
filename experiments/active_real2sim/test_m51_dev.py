from pathlib import Path
import tempfile
import unittest

from m51_dev import decide


class DevTest(unittest.TestCase):
    def test_isolated_program_and_forbidden_operation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = """import os, json, sys
assert not os.listdir(".")
assert "M4_PANDA" not in os.environ
assert json.load(sys.stdin)["initial"]["frame"] == 0
print(json.dumps(dict(hypothesis="test", preview={"x": 1}, parameters={},
                      command={"op":"end_exploration"})))
"""
            with self.assertRaisesRegex(ValueError, "trajectory"):
                decide(root, code, {"initial": {"frame": 0}})
            self.assertEqual((root/"program.py").read_text(), code)
            self.assertIn("preview", (root/"execution.json").read_text())
            self.assertIn("trajectory", (root/"failure.json").read_text())


if __name__ == "__main__":
    unittest.main()
