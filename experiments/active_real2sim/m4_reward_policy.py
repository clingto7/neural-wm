"""Standard-library top RGB registration and fitted-Q dispatch for upright poses."""
import base64
import json
import math
import sys

from m4_stroke import commands


def locate(frame, boxes, goal):
    image = frame["rgb"]
    rgb = base64.b64decode(image["data"])
    width = image["shape"][1]
    T, K = frame["world_T_camera"], frame["K"]
    height = .0003 if goal else max(box[5] for box in boxes)
    points = []
    for i in range(0, len(rgb), 3):
        r,g,b = rgb[i:i+3]
        if not ((g-r > 45 and b-r > 45) if goal else (r-b > 70 and r-g > 15)):
            continue
        v,u = divmod(i//3, width)
        x,y = (u-K[0][2])/K[0][0], (v-K[1][2])/K[1][1]
        a,b,c = [row[0]*x + row[1]*y + row[2] for row in T[:3]]
        d = (height-T[2][3])/c
        points.append((T[0][3]+a*d, T[1][3]+b*d))
    if len(points) < 30:
        raise ValueError("insufficient visual support")
    best = None
    for j in (range(-50,51,2) if goal else [0]):
        yaw = j/100
        c,s = math.cos(yaw), math.sin(yaw)
        top = max(-x*s+y*c for x,y in points)
        edge = [x*c+y*s for x,y in points if -x*s+y*c >= top-.006]
        rank = len(edge), max(edge)-min(edge), -abs(yaw)
        if best is None or rank > best:
            best = rank
            bar = max(boxes,key=lambda box:box[4])
            dx,dy = .5*(min(edge)+max(edge)-bar[0]-bar[3]), top-bar[4]
            pose = [dx*c-dy*s,dx*s+dy*c,yaw]
    if best[1] < .06:
        raise ValueError("short edge")
    return pose


def choose(weights, delta):
    g = [v/k for v,k in zip(delta, [.05,.05,.35])]
    features = [1., *g, sum(x*x for x in g)]
    return max(range(len(weights)),key=lambda i:sum(a*b for a,b in zip(weights[i],features)))


if __name__ == "__main__":
    with open("world") as f:
        boxes = json.load(f)["world"]["boxes_m"]
    with open("weights") as f:
        model = json.load(f)
    pending = []
    for index,line in enumerate(sys.stdin):
        frame = json.loads(line)["observation"]
        if not index:
            try:
                start,goal = [locate(frame["top"],boxes,k) for k in (False,True)]
                i = choose(model["weights"],[b-a for a,b in zip(start,goal)])
                pending = commands(start,model["actions"][i])
                pending[0]["diagnostics"] = dict(start=start,goal=goal,action=i)
            except ValueError:
                pending = []
        action = pending.pop(0) if pending else dict(op="end_attempt",reason="stopped")
        if action["op"] == "trajectory":
            action["latest"] = True
        print(json.dumps(action),flush=True)
