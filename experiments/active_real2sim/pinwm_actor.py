"""One-stroke visual PPO actor trained on the identified Bullet surrogate."""
import json
from pathlib import Path
import sys

import numpy as np

from target_client import decode_camera


def observe(top, shape, task):
    rgb, _ = decode_camera(top)
    r,g,b = rgb.astype(float).transpose(2,0,1)
    K, T = np.array(top["K"]), np.array(top["world_T_camera"])

    def locate(mask, height):
        v,u = np.nonzero(mask)
        if len(v) < 40:
            raise ValueError("insufficient visual support")
        ray = T[:3,:3] @ np.linalg.solve(K, [u.mean()+.5, v.mean()+.5, 1.])
        return (T[:3,3] + ray*(height-T[2,3])/ray[2])[:2]

    w,l,t,s = [shape[k] for k in ("width","length","thickness","stem")]
    offset = np.average([(l-t)/2, -t/2], weights=[w*t, s*(l-t)])
    obj = locate((r-b>65)&(r-g>24),shape["height"])-[0.,offset]
    goal = locate((b-r>60)&(g-r>60),0.)
    if task == "pose":
        goal[1] -= offset
    return obj, features(obj, goal)


def features(obj, goal):
    return np.clip((goal-obj-[0.,.135])/[.07,.06], -1.5, 1.5).astype(np.float32)


def endpoints(obj, action):
    lateral, travel = np.clip(action, -1., 1.)
    return obj+[0.,-.16], obj+[.06*lateral,.022+.05*travel]


def commands(obj, action):
    start, end = endpoints(obj, action)
    return dict(op="trajectory", level="L1", latest=True, waypoints=[
        dict(steps=n,target=p) for n,p in [(1200,[*start,.19]), (1450,[*start,.029]),
        (2000,[*end,.029]), (1450,[*end,.19]), (1900,[0.,-.16,.19])]])


def predict(weights, x):
    for i in range(3):
        x = weights[f"w{i}"] @ x + weights[f"b{i}"]
        if i < 2:
            x = np.tanh(x)
    return np.clip(x,-1.,1.)


if __name__ == "__main__":
    shape = json.loads(Path("world").read_text())["shape"]
    with np.load("weights", allow_pickle=False) as archive:
        weights = dict(archive)
    acted = False
    for line in sys.stdin:
        packet = json.loads(line)
        if acted:
            reply = dict(op="end_attempt", reason="stopped")
        else:
            obj, x = observe(packet["observation"]["top"],shape,packet["task"]["task"])
            reply = commands(obj,predict(weights,x))
            acted = True
        print(json.dumps(reply,allow_nan=False),flush=True)
