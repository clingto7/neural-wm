"""Mac-side programmable client for one continuous public station stream."""

import json


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


class Session:
    def __init__(self, probe, run, replies, requests, record):
        self.probe, self.run = probe, run
        self.replies, self.requests, self.record = replies, requests, record

    def step(self, code):
        if type(code) is not str or len(code.encode()) > 16384:
            raise ValueError("program exceeds limit")
        if self.probe() is not True:
            raise RuntimeError("sandbox checks failed")
        self.record("code", code)
        frame = self.call({"op": "sense"})
        output = self.run(code, frame)
        self.record("stdout", output)
        request = json.loads(output, object_pairs_hook=unique_fields)
        note = request.pop("note", "") if isinstance(request, dict) else ""
        if not isinstance(note, str) or len(note) > 1024:
            raise ValueError("invalid program note")
        if request == {"op": "sense"}:
            return dict(frame, note=note)
        if not isinstance(request, dict) or set(request) != {"op", "level", "waypoints"}:
            raise ValueError("expected trajectory")
        points = request["waypoints"]
        if (request["op"] != "trajectory" or request["level"] not in ("L0", "L1")
                or not isinstance(points, list) or not 1 <= len(points) <= 16):
            raise ValueError("invalid trajectory")
        width = 7 if request["level"] == "L0" else 3
        total = 0
        for point in points:
            if (not isinstance(point, dict) or set(point) != {"steps", "target"}
                    or type(point["steps"]) is not int or point["steps"] < 1
                    or not isinstance(point["target"], list) or len(point["target"]) != width
                    or not all(type(v) in (int, float) and -10 <= v <= 10 for v in point["target"])):
                raise ValueError("invalid waypoint")
            total += point["steps"]
        if total > 1000:
            raise ValueError("action exceeds 1000 ticks")
        return dict(self.call(request), note=note)

    def call(self, request):
        self.record("request", request)
        print(json.dumps(request, allow_nan=False), file=self.requests, flush=True)
        line = self.replies.readline(16 << 20)
        if not line.endswith("\n"):
            raise RuntimeError("station reply truncated")
        reply = json.loads(line)
        self.record("reply", reply)
        if "error" in reply:
            raise RuntimeError("station: " + str(reply["error"]))
        return reply
