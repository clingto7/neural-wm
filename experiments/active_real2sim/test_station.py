"""Public contract at the point where acquisition and control meet."""
import io
import json
import unittest

from m21_server import serve
from station import Station


class Stream:
    tick = 0

    def snapshot(self):
        return {"encoder": {"time_s": self.tick / 1000},
                "top": {"time_s": self.tick // 100 / 10}}

    def extensions(self):
        def reject(*args):
            raise ValueError
        return dict(observe=reject, jog=reject)


def move(request, rig, record):
    for i in range(1, 201):
        rig.tick = i
        record(i / 1000, [0.]*7, [999.]*7)
    return {"ok": True}


class StationTest(unittest.TestCase):
    def test_motion_emits_each_frame_once_without_private_telemetry(self):
        stream = Stream()
        endpoint = Station(stream, move)
        output = io.StringIO()
        serve(stream, ['{"op":"observe"}', '{"op":"jog","delta_rad":0}',
                       '{"op":"trajectory"}'], output, io.StringIO(),
              extensions=endpoint.extensions())
        before, jog, result = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(before, {"error": "invalid_request"})
        self.assertEqual(jog, before)
        self.assertNotIn("999", str(result))
        self.assertEqual([x["time_s"] for x in result["samples"]["top"]], [0., .1, .2])
        self.assertEqual(len(result["samples"]["encoder"]), 21)
