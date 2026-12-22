import io
import json
import unittest

import numpy as np

from m21_server import serve


class EncoderRig:
    def __init__(self):
        self.q = np.zeros(7)
        self.t = 0.

    def encoders(self):
        return self.t, self.q.copy()

    def jog(self, delta, record):
        self.q[0] += delta
        self.t += .1
        record(self.t, [delta * 10] + [0.] * 6, self.q.tolist())


def session(lines, rig=None):
    out, audit = io.StringIO(), io.StringIO()
    serve(rig or EncoderRig(), io.StringIO('\n'.join(lines)), out, audit)
    return [[json.loads(line) for line in stream.getvalue().splitlines()]
            for stream in (out, audit)]


class PublicSession(unittest.TestCase):
    def test_registered_operation(self):
        out, audit = io.StringIO(), io.StringIO()
        serve(EncoderRig(), ['{"op":"ping"}', '{"op":"ping","extra":0}'], out, audit,
              extensions={"ping": self.ping})
        self.assertEqual(list(map(json.loads, out.getvalue().splitlines())),
                         [{"ok": True}, {"error": "invalid_request"}])

    @staticmethod
    def ping(request, rig, record):
        if len(request) != 1:
            raise ValueError
        return {"ok": True}

    def test_external_motion(self):
        replies, audit = session(['{"op":"observe"}', '{"op":"jog","delta_rad":0.01}',
                                  '{"op":"observe"}'])
        self.assertEqual(replies[0], dict(time_s=0, joint_rad=[0]*7,
                                          calibration=dict(encoder_offset_rad=[0]*7)))
        self.assertEqual(replies[1], {"ok": True})
        self.assertEqual(replies[2]["joint_rad"], [.01]+[0]*6)
        self.assertGreater(replies[2]["time_s"], replies[0]["time_s"])
        self.assertEqual([row["event"] for row in audit],
                         ["request","observation","request","execution","ack","request","observation"])

    def test_invalid_requests_preserve_observation(self):
        bad = ['{', '[]', '{"op":"reset"}', '{"op":"observe","path":"secret"}',
               '{"op":"jog","delta_rad":true}', '{"op":"jog","delta_rad":1}',
               '{"op":"jog","delta_rad":NaN}', '{"op":"jog","delta_rad":0,"delta_rad":0}']
        replies, audit = session(['{"op":"observe"}', *bad, '{"op":"observe"}'])
        self.assertEqual(replies[0], replies[-1])
        self.assertEqual(replies[1:-1], [{"error":"invalid_request"}]*len(bad))
        self.assertEqual(sum(r["event"] == "rejected" for r in audit), len(bad))
        self.assertFalse(any(r["event"] == "execution" for r in audit))

    def test_backend_failure_ends_session_privately(self):
        class Broken(EncoderRig):
            def encoders(self):
                raise ValueError("private asset path")
        replies, _ = session(['{"op":"observe"}']*2, Broken())
        self.assertEqual(replies, [{"error":"unavailable"}])

    def test_bad_sensor_shape_fails_closed(self):
        class WrongWidth(EncoderRig):
            def encoders(self):
                return 0., np.zeros(14)
        replies, _ = session(['{"op":"observe"}'], WrongWidth())
        self.assertEqual(replies, [{"error":"unavailable"}])


class ClientRoundtrip(unittest.TestCase):
    def test_external_client_never_retries_uncertain_motion(self):
        from target_client import TargetClient
        replies = io.StringIO('{"error":"invalid_request"}\n{"ok":true}\n')
        requests = io.StringIO()
        api = TargetClient(replies, requests)
        self.assertEqual(api.call("reset"), {"error": "invalid_request"})
        self.assertTrue(api.call("jog", delta_rad=.01)["ok"])
        with self.assertRaises(EOFError):
            api.call("jog", delta_rad=.01)
        self.assertEqual(len(requests.getvalue().splitlines()), 3)
        with self.assertRaises(ValueError):
            api.call("jog", delta_rad=float("nan"))
        self.assertEqual(len(requests.getvalue().splitlines()), 3)
