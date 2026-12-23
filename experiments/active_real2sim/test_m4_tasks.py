"""Exercise M4 through public JSONL only; examine server events after the fact."""
import io
import json
import unittest

from m21_server import serve
from m4_tasks import TaskSession
from station import Station
from test_m24_life import Device

END = dict(op="end_exploration", snapshot_sha256="b"*64)
SENSE = dict(op="sense")
ERROR = dict(error="invalid_request")


def run(requests, task="pose", incident=None, **options):
    device = Device()
    device.reset = lambda xy, task, goal: setattr(device, "marker", list(goal))
    events = []
    session = TaskSession(Station(device, device.motion), device.reset, lambda: incident,
                          events.append, task=task, seed=11, **options)
    output = io.StringIO()
    serve(device, map(json.dumps, requests), output, io.StringIO(), extensions=session.extensions())
    return list(map(json.loads, output.getvalue().splitlines())), events


class RevealTest(unittest.TestCase):
    def test_blind_then_example(self):
        starts = []
        for task in ("pose", "region"):
            replies, events = run([SENSE, dict(op="deploy"), dict(op="end_exploration"),
                                   END, SENSE, END], task)
            starts.append(replies[0])
            self.assertIsNone(replies[0]["top"]["pixel"])
            self.assertEqual(replies[1:3] + replies[4:], [ERROR]*4)
            self.assertEqual(replies[3]["task"], task)
            self.assertEqual(set(replies[3]), {"phase", "task", "brief"})
            self.assertIn("start", replies[3]["brief"]["example"])
            self.assertEqual([r["event"] for r in events],
                             ["session", "end_exploration", "snapshot", "task_reveal"])
            self.assertEqual(events[2]["sha256"], END["snapshot_sha256"])
        self.assertEqual(*starts)

    def test_incident_hides_task_until_receipt(self):
        for reason in ("timeout", "drop"):
            replies, _ = run([dict(op="trajectory"), SENSE, END], incident=reason)
            self.assertEqual(replies[0]["phase"], "snapshot_pending")
            self.assertNotIn("task", replies[0])
            self.assertEqual(replies[1], ERROR)
            self.assertEqual(replies[2]["task"], "pose")


DEPLOY = dict(op="deploy", policy="a"*64, world="frozen", weights="none", tools="v1",
              permissions="motion", feedback="closed_loop")
STOP = dict(op="end_attempt", reason="stopped")


class CasesTest(unittest.TestCase):
    def test_paired_goals_and_retries(self):
        changed = dict(DEPLOY, policy="c"*64)
        retry = dict(changed, retry=0)
        requests = [END, DEPLOY, SENSE, DEPLOY, STOP, SENSE, changed, retry, DEPLOY, SENSE,
                    STOP, retry, SENSE, STOP, retry]
        replies, events = run(requests)
        self.assertEqual([i for i, r in enumerate(replies) if r == ERROR], [3,5,6,7,14])
        self.assertEqual([replies[i]["case"] for i in (1,8,11)], [0,1,0])
        self.assertNotEqual(replies[2], replies[9])
        self.assertEqual(replies[2], replies[12])
        self.assertFalse(any("score" in r or "success" in r for r in replies))

        import math
        from m4_eval import evaluate
        for row in events:
            if row["event"] == "reset":
                x,y,a = row["goal"]
            if row["event"] == "end_attempt":
                row.update(time_s=1., object_xyz_m=[x,y,.02], object_quat_wxyz=[
                    math.cos(a/2), 0., 0., math.sin(a/2)])
                if row["attempt"] == 1:
                    row["reason"] = "aborted"
        rows = [dict(lifecycle=r) for r in events]
        result = evaluate(rows)
        self.assertEqual(result["first_success_rate"], .5)
        self.assertEqual(result["success_at_k"], 1.)
        self.assertAlmostEqual(result["cases"][1][0]["score"], 1.)
        next(e for e in events if e["event"]=="deploy")["binding"]["world"]="tamper"
        with self.assertRaises(ValueError):
            evaluate(rows)

    def test_timeout_and_early_disconnect(self):
        from m4_eval import evaluate
        replies, events = run([END, DEPLOY, dict(op="trajectory"), DEPLOY], incident="timeout")
        self.assertEqual(replies[2]["phase"], "rework")
        for r in events:
            if r["event"] == "end_attempt":
                r.update(object_xyz_m=[0.,0.,.02], object_quat_wxyz=[1.,0.,0.,0.], time_s=1.)
        result = evaluate([dict(lifecycle=r) for r in events])
        self.assertEqual(result["first_success_rate"], 0.)
        self.assertEqual(result["cases"][1][0]["reason"], "incomplete")


if __name__ == "__main__":
    for packet in [SENSE, END, DEPLOY, SENSE, STOP, DEPLOY, SENSE, STOP]:
        print(json.dumps(packet))
