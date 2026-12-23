"""PIN session boundary and retry ordering without a simulator."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from m4_package import digest
from pinwm_system import method


class SessionTests(unittest.TestCase):
    def simulate(self, changed=False):
        order = []
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)
            snapshot = out/"frozen.json"

            def probe(client, root):
                order.append("probe")
                (root/"public.jsonl").write_text("{}")

            class Client:
                def call(self, op, **args):
                    assert op == "end_exploration"
                    assert args == dict(snapshot_sha256=digest(snapshot))
                    order.append("reveal")
                    return dict(phase="development",task="pose")

            def command(argv, **kwargs):
                name = argv[2].name
                order.append(name)
                if name == "pinwm_identify.py":
                    snapshot.write_text("{}")
                elif name == "pinwm_train.py":
                    self.assertTrue((out/"brief.json").exists())
                    argv[4].mkdir()
                    (argv[4]/"world").write_text("changed" if changed else "{}")
                else:
                    self.fail("unexpected program")

            def package(trained, root):
                order.append("package")
                root.mkdir()
                (root/"actor.zip").write_bytes(b"frozen")
                return digest(root/"actor.zip"), None

            def launch(client, archive, tag, task, retry, record):
                self.assertEqual(digest(archive), tag)
                self.assertEqual(task["task"],"pose")
                order.append(retry)
                record(dict(retry=retry))
                return dict(phase="rework")

            with patch("pinwm_system.record",probe), patch("pinwm_system.subprocess.run",command), \
                 patch("pinwm_system.package",package), patch("pinwm_system.deploy",launch):
                method(Client(),None,out,"fake/bin/python",2,1)
            self.assertEqual(order,["probe","pinwm_identify.py","reveal","pinwm_train.py","package",
                                    None,None,0,1])
            self.assertEqual([json.loads(r)["retry"] for r in (out/"actions").read_text().splitlines()],
                             [None,None,0,1])

    def test_order(self):
        self.simulate()

    def test_snapshot_mutation_blocks_deploy(self):
        with self.assertRaisesRegex(ValueError,"frozen world changed"):
            self.simulate(changed=True)
