import io
import json
import unittest

from m26 import trial


class ProtocolTest(unittest.TestCase):
    def test_program_walks_public_stream(self):
        frame = {"encoder": {"joint_rad": [0.] * 7}, "top": {}}
        replies = [frame, {}, {"phase": "development", "task": "region"},
                   frame, {"phase": "deployment", "attempt": 1}, frame, {}, {"phase": "rework"}]
        requests = io.StringIO()
        entries = []
        trial(io.StringIO("".join(json.dumps(r) + "\n" for r in replies)), requests,
              lambda *args: None, lambda data: None, entries)
        sent = [json.loads(line) for line in requests.getvalue().splitlines()]
        self.assertEqual([r["op"] for r in sent], ["sense", "trajectory", "end_exploration",
                         "sense", "deploy", "sense", "trajectory", "end_attempt"])
        self.assertEqual(entries[0]["observation_seqs"], [0, 3])
        self.assertIn(sent[4]["policy"], entries[0]["artifacts"])

    def test_operator_cannot_declare_success(self):
        class Operator:
            def choose(self, frame, role, record):
                return "submitted"

            def run(self, source, frame):
                return '{"op":"end_attempt","reason":"success"}'

        requests = io.StringIO()
        with self.assertRaisesRegex(ValueError, "expected trajectory"):
            trial(io.StringIO('{"encoder":{}}\n'), requests, lambda *args: None,
                  lambda data: None, [], Operator())
        self.assertEqual(requests.getvalue().splitlines(), ['{"op": "sense"}'])

    def test_comparison_rejects_different_reset(self):
        from m26_collect import matched
        session = dict(fixture="m24.1", protocol="main", task="pose", seed=24,
                       profile="B", budget_s=8)
        a = dict(session=session, resets=[dict(xy_m=[0., .01])])
        b = dict(session=session, resets=[dict(xy_m=[0., .02])])
        with self.assertRaisesRegex(ValueError, "reset"):
            matched(a, b)

    def test_collection_replays_scripted_stopped_attempt(self):
        import hashlib
        from pathlib import Path
        import subprocess
        import sys
        import tempfile

        from m21_server import serve
        from m24_life import Lifecycle
        from station import Station
        from test_m24_life import Device

        class EncodedDevice(Device):
            def snapshot(self):
                return dict(super().snapshot(), encoder=dict(time_s=self.tick/1000, joint_rad=[0.]*7))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            artifacts.mkdir()
            entries = []
            dev = EncodedDevice()
            with (root / "audit").open("w") as audit, (root / "trace.jsonl").open("w") as trace:
                def event(row):
                    row.update(frame=dev.tick, time_s=dev.tick/1000)
                    if row["event"] == "end_attempt":
                        row.update(object_xyz_m=[1., 0., .02], object_quat_wxyz=[1, 0, 0, 0])
                    print(json.dumps(dict(lifecycle=row)), file=audit)

                life = Lifecycle(Station(dev, dev.motion), dev.reset, lambda: None, event)

                import socket
                import threading
                client, server = socket.socketpair()
                with client, server, client.makefile("r") as inp, client.makefile("w") as out, server.makefile("r") as src, server.makefile("w") as dst:
                    worker = threading.Thread(target=serve, args=(dev, src, dst, audit),
                                              kwargs=dict(extensions=life.extensions()))
                    worker.start()
                    try:
                        trial(inp, out, lambda e,d: print(json.dumps(dict(event=e,data=d)), file=trace),
                              lambda b: (artifacts/hashlib.sha256(b).hexdigest()).write_bytes(b), entries)
                    finally:
                        client.shutdown(socket.SHUT_WR)
                        worker.join()
                life.event("session_end")
            data = dict(code_revision="fixture", method=entries, mode="program",
                        trace_sha256=hashlib.sha256((root/"trace.jsonl").read_bytes()).hexdigest())
            (root/"method.json").write_text(json.dumps(data))
            result = subprocess.check_output([sys.executable, "-B", str(Path(__file__).with_name("m26_collect.py")),
                                              "seal", str(root), str(root/"audit")], text=True)
            self.assertEqual(result.strip(), hashlib.sha256((root/"ledger.json").read_bytes()).hexdigest())

class FrozenTest(unittest.TestCase):
    def test_multistep_binding(self):
        from m26_collect import check_execution
        frame = {"encoder": {"joint_rad": [0.] * 7}}
        replies = [frame, {}, {"phase": "development", "task": "region"},
                   frame, {"phase": "deployment", "attempt": 1}, frame, {},frame,{}, {"phase":"rework"}]
        log = []
        trial(io.StringIO("".join(json.dumps(r)+"\n" for r in replies)),io.StringIO(),
              lambda e,d: log.append(dict(event=e,data=d)), lambda raw:None, [], rounds=2)
        check_execution(log)
        last = [r for r in log if r["event"]=="code"][-1]
        failed = log[:max(i for i,row in enumerate(log) if row is last)+1]+[dict(event="failure",data="sandbox process failed")]
        with self.assertRaises(ValueError):
            check_execution(failed)
        check_execution(failed, disconnected=True)
        last["data"] += " "
        with self.assertRaises(ValueError):
            check_execution(log)
