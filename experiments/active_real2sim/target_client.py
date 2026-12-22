"""Public synchronous JSONL client. Only the two protocol streams are needed."""
import json


class TargetClient:
    def __init__(self, replies, requests):
        self.replies = replies
        self.requests = requests

    def call(self, op, **fields):
        """One request, one reply. Never retry a potentially executed motion."""
        request = json.dumps(dict(op=op, **fields), allow_nan=False)
        print(request, file=self.requests, flush=True)
        line = self.replies.readline()
        if not line:
            raise EOFError("target session ended")
        reply = json.loads(line)
        if not isinstance(reply, dict):
            raise ValueError("invalid target reply")
        return reply


def decode_camera(frame):
    """Return read-only RGB bytes and optical-axis depth in metres."""
    import base64
    import numpy as np

    h, w, channels = frame["rgb"]["shape"]
    if (type(h) is not int or type(w) is not int or min(h, w) <= 0 or
            channels != 3 or frame["depth_m"]["shape"] != [h, w]):
        raise ValueError("invalid RGB-D dimensions")

    def unpack(field, dtype, shape):
        packet = frame[field]
        if packet["dtype"] != dtype:
            raise ValueError("unexpected pixel format")
        data = base64.b64decode(packet["data"], validate=True)
        return np.frombuffer(data, dtype=dtype).reshape(shape)

    return unpack("rgb", "|u1", (h, w, 3)), unpack("depth_m", "<f4", (h, w))
