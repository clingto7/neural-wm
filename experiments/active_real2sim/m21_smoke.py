"""External method. Write requests to stdout and read replies from stdin."""
import json
import sys


def call(**request):
    print(json.dumps(request), flush=True)
    return json.loads(input())


def check(condition):
    if not condition:
        raise SystemExit("unexpected protocol response")


def observe():
    obs = call(op="observe")
    check(set(obs) == {"time_s", "joint_rad", "calibration"})
    check(len(obs["joint_rad"]) == 7)
    check(obs["calibration"] == {"encoder_offset_rad": [0]*7})
    return obs


if __name__ == "__main__":
    before = observe()
    check(call(op="jog", delta_rad=1) == {"error": "invalid_request"})
    check(observe() == before)
    check(call(op="jog", delta_rad=.01) == {"ok": True})
    after = observe()
    check(after["time_s"] > before["time_s"])
    check(after["joint_rad"][0] > before["joint_rad"][0])
    print("M2.1 smoke passed", file=sys.stderr)
