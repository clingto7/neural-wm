"""Forward then lateral: reserve rotation correction for a short final stroke."""
import json
from pathlib import Path
import sys
import time

import mujoco as mj
import numpy as np

from m4_mpc import forecast, locate, rotation


def stroke(a,b,ticks):
    points = [(1400,[*a,.135]),(850,[*a,.029]),(ticks,[*b,.029]),
              (800,[*b,.135]),(1300,[0.,-.16,.19])]
    return dict(op="trajectory",latest=True,level="L1",
                waypoints=[dict(steps=n,target=p) for n,p in points])


def forward(model, boxes, state, goal):
    stem = min(boxes,key=lambda box:box[1])
    dist = goal[1]-state[1]
    if dist < .025:
        raise ValueError("outside forward range")
    center = [.5*(stem[0]+stem[3]),stem[1]-.012]
    contact = state[:2]+rotation(state[2])@center
    ticks = round(1000*(dist+.02)/.095)
    options = []
    # A small right bias compensates consistent clockwise drift in the
    # development camera/controller pair, even on an apparently central push.
    bias = .004
    for dx in [bias-.003,bias,bias+.003]:
        a = contact+[dx,-.02]
        b = contact+[dx,dist]
        pred = forecast(model,state,a,b,ticks)
        # Long forward simulations exhibit bifurcating rotation. Keep the line
        # of action near the middle of the observed stem.
        cost = abs(pred[1]-goal[1])+.015*abs(pred[2]-goal[2])+2*abs(dx-bias)
        options.append(dict(a=a.tolist(),b=b.tolist(),ticks=ticks,prediction=pred.tolist(),cost_m=cost))
    return options


def side(model, boxes, state, goal):
    stem = min(boxes,key=lambda box:box[1])
    R = rotation(state[2])
    dx = (R.T@(goal[:2]-state[:2]))[0]
    delta = goal[2]-state[2]
    # A displacement along the object's x axis produces angular motion
    # proportional to the contact lever arm. Bias the search toward a lever
    # consistent with the residual yaw and predicted horizontal translation.
    lever = -.024-.065**2*delta*dx/(dx**2+.005**2)
    lo,hi = stem[1]+.021,stem[4]-.020
    lever = np.clip(lever,lo,hi)
    options = []
    for direction in ([-1,1] if abs(dx)<.005 else [np.sign(dx)]):
        x = (stem[0] if direction>0 else stem[3])-direction*.012
        for y in np.unique(np.clip(lever+np.linspace(-.009,.009,7),lo,hi)):
            contact = state[:2]+R@[x,y]
            a = contact-R@[direction*.019,0.]
            # Match the contacted material point in the target pose.
            end = goal[:2]+rotation(goal[2])@[x,y]
            for adjust in (.002,.006,.010):
                b = end+R@[direction*adjust,0.]
                if np.abs([a,b]).max()>.235 or (R.T@(b-contact))[0]*direction<.002:
                    continue
                ticks = round(1000*np.linalg.norm(a-b)/.085)
                pred = forecast(model,state,a,b,ticks)
                cost = np.linalg.norm(pred[:2]-goal[:2])+.084*abs(pred[2]-goal[2])
                penalty = 2*abs(y-lever)+abs(adjust-.006)
                options.append(dict(a=a.tolist(),b=b.tolist(),ticks=ticks,prediction=pred.tolist(),
                                    cost_m=cost,penalty_m=penalty))
    return options


def run():
    model = mj.MjModel.from_binary_path("estimate.mjb")
    boxes = np.asarray(json.loads(Path("controller.json").read_text())["boxes"])
    goal = None
    pushes = 0
    for line in sys.stdin:
        packet = json.loads(line)
        reply = packet["observation"]
        cmd = dict(op="end_attempt",reason="stopped")
        if pushes<2 and "samples" in reply:
            cmd = dict(op="sense")
        elif pushes<2:
            start = time.monotonic()
            frame = reply["top"]
            try:
                state = locate(frame,boxes)
                if goal is None:
                    goal = locate(frame,boxes,True,packet["task"]["task"]=="region")
                options = (forward if not pushes else side)(model,boxes,state,goal)
                best = min(options,key=lambda o:o["cost_m"]+o.get("penalty_m",0.))
                info = dict(state=state.tolist(),goal=goal.tolist(),options=options,
                            selected=options.index(best))
                if pushes==0 or abs(goal[0]-state[0]) > .012 or best["cost_m"] < np.linalg.norm(goal[:2]-state[:2])+.084*abs(goal[2]-state[2]):
                    cmd = stroke(best["a"],best["b"],best["ticks"])
                pushes += 1
            except ValueError as exc:
                info = dict(error=str(exc))
            cmd["diagnostics"] = dict(**info,time_s=frame["time_s"],planning_s=time.monotonic()-start)
        print(json.dumps(cmd,allow_nan=False),flush=True)


if __name__ == "__main__":
    run()
