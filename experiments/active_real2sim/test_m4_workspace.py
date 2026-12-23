import json
from pathlib import Path
import sys
import tempfile
import unittest

from m4_workspace import Workspace
from m4_workspace_demo import controlled
from test_m4_package import Client


class Station(Client):
    def call(self, op, **args):
        if op == "end_exploration":
            return dict(phase="development", task="pose")
        return super().call(op, **args)


@unittest.skipUnless(sys.platform == "darwin", "requires macOS kernel sandbox")
class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.private = self.out/"private"
        self.private.write_text("hidden")
        self.evaluation = self.out/"audit"
        self.evaluation.write_text("score")
        self.station = Station()
        self.log = []
        self.space = Workspace(self.station, self.out, lambda k,v: self.log.append((k,v)),
                               self.private, self.evaluation)
        self.addCleanup(self.space.close)

    def test_isolation_and_frozen_copy(self):
        result = controlled(self.space)
        self.assertEqual(len(result["attempts"]), 2)
        self.assertEqual(json.loads((self.out/"snapshot").read_text())["observed"]["time_s"], .01)
        self.assertEqual((self.space.work/"world").read_text(), "edited")
        self.assertTrue(self.space.finished)
        self.assertEqual([r["passed"] for k, r in self.log if k == "isolation"], [True])
        self.assertEqual([r["result"]["status"] == 0 for k,r in self.log if k=="run"],
                         [True, False, True])

    def test_private_paths_and_process_denied(self):
        for code in (f"open({str(self.private)!r}).read()", f"open({str(self.evaluation)!r},'w')",
                     "import socket; socket.socket().bind(('127.0.0.1',0))",
                     "import subprocess;subprocess.run(['/usr/bin/true'])"):
            result = self.space.invoke("run", dict(code=code))
            self.assertNotEqual(result["status"], 0)
            self.assertIn("PermissionError", result["stderr"])
        self.assertEqual(self.evaluation.read_text(), "score")

    def test_deployment_cannot_read_private_file(self):
        (self.space.work/"world").write_text("{}")
        self.space.invoke("reveal",{})
        package = self.space.work/"package"
        (package/"policy.json").write_bytes((Path(__file__).parent/"m4_example/policy.json").read_bytes())
        (package/"policy.py").write_text(f"""input()
try:
    open({str(self.private)!r}).read()
except PermissionError:
    print('{{"op":"end_attempt","reason":"stopped"}}')
else:
    raise RuntimeError("private path readable")
""")
        self.assertEqual(len(self.space.invoke("publish",{})["attempts"]),2)

    def test_no_lifecycle_bypass(self):
        for tool, args in [("move",dict(request='{"op":"deploy"}')), ("publish",{}), ("audit",{})]:
            with self.assertRaises(ValueError):
                self.space.invoke(tool,args)
        self.assertEqual(self.station.calls, [])

    def test_probe_is_mandatory(self):
        with self.assertRaises(ValueError):
            Workspace(self.station, self.out, None, self.private, self.private)
        self.assertEqual(self.station.calls, [])

    def test_host_does_not_follow_links(self):
        (self.space.work/"world").symlink_to(self.private)
        with self.assertRaises(ValueError):
            self.space.invoke("reveal",{})
        self.assertFalse((self.out/"snapshot").exists())
