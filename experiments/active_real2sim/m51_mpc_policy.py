"""Standard-library P0 policy. Local translation model, shrinking horizon."""
import math
from itertools import product


def plan(model, xy, goal, horizon):
    delta = [g-x for g, x in zip(goal["center_m"], xy)]
    distance = math.hypot(*delta)
    axis = [d/distance for d in delta] if distance else [0., 1.]
    moves = list(zip(model["commands_m"], model["motion_m"]))
    # The second step can hold. Penalize intermediate error to prefer early progress.
    scores = []
    for sequence in product(moves, *([moves + [(None, 0.)]]*(horizon-1))):
        residual = distance
        cost = 0.
        for _, motion in sequence:
            residual -= motion
            cost += residual**2
        scores.append((cost, sequence[0]))
    _, (offset, motion) = min(scores)
    return dict(end_m=[x+offset*u for x, u in zip(xy, axis)], axis=axis,
                predicted_m=motion, candidates=len(scores), distance_m=distance)


def locate(camera, top):
    import base64
    import struct

    packet = camera["depth_m"]
    width = packet["shape"][1]
    eye = [row[3] for row in camera["world_T_camera"]]
    depth = eye[2]-top
    k = camera["K"]
    pixels = [divmod(i, width) for i, (d,) in enumerate(
        struct.iter_unpack("<f", base64.b64decode(packet["data"]))) if abs(d-depth) < .006]
    if len(pixels) < 12:
        raise ValueError("lost object")
    v, u = [sum(a)/len(a)+.5 for a in zip(*pixels)]
    return [eye[0]+(u-k[0][2])*depth/k[0][0], eye[1]-(v-k[1][2])*depth/k[1][1]]


def deadline(frame):
    end = min(frame+1800, 7500)
    if end-frame < 500:
        raise ValueError("insufficient command margin")
    return end


def policy(model, obs):
    import time

    def move(xy, z, decision=None):
        end = deadline(obs["frame"])
        target = [*xy, z, 0, 1, 0, 0]
        diag = dict(frame=obs["frame"], camera_s=obs["top"]["time_s"],
                    sensed_tcp_m=[r[3] for r in obs["encoder"]["world_T_tcp"][:3]],
                    decision=decision)
        ack = yield dict(op="trajectory", level="L1", points=[dict(frame=end, target=target)],
                         diagnostics=diag)
        if not ack.get("ok"):
            raise ValueError("trajectory rejected")
        time.sleep(max(0., (end-ack["frame"])/1000))
        result = yield dict(op="sense", diagnostics=dict(ack=ack))
        while result["frame"] < end:
            result = yield dict(op="sense")
        return result

    try:
        for horizon in (2, 1):
            xy = locate(obs["top"], model["top_m"])
            decision = plan(model, xy, obs["goal"], horizon)
            decision.update(xy_m=xy, goal=obs["goal"])
            if horizon == 2:
                axis = decision["axis"]
                approach = [x-u*(model["radius_m"]+.03) for x, u in zip(xy, axis)]
                obs = yield from move(approach, .19, decision)
                obs = yield from move(approach, model["low_m"])
            elif decision["distance_m"] < .015 or sum(
                    a*b for a, b in zip(axis, decision["axis"])) < .5:
                # A reversal requires a fresh approach, outside the remaining budget.
                decision["hold"] = True
                decision["end_m"] = last
            last = decision["end_m"]
            obs = yield from move(last, model["low_m"], decision if horizon == 1 else None)
        yield dict(op="end_attempt", reason="stopped", diagnostics=dict(
            frame=obs["frame"], sensed_tcp_m=[r[3] for r in obs["encoder"]["world_T_tcp"][:3]]))
    except ValueError as exc:
        yield dict(op="end_attempt", reason="aborted", diagnostics=dict(error=str(exc)))


if __name__ == "__main__":
    import json
    import sys

    with open("world") as stream:
        controller = policy(json.load(stream), json.loads(input())["observation"])
    action = next(controller)
    print(json.dumps(action), flush=True)
    for line in sys.stdin:
        print(json.dumps(controller.send(json.loads(line)["observation"])), flush=True)
