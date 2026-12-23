"""Public observation controller for approximately upright colored tabletop pushes."""
import base64
import json
from pathlib import Path
import sys
import time

import mujoco as mj
import numpy as np


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def locate(frame, boxes, goal=False, region=False):
    """Align the top support edge in world XY against the reconstructed footprint."""
    packet = frame["rgb"]
    rgb = np.frombuffer(base64.b64decode(packet["data"]), "u1").reshape(packet["shape"])
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    mask = ((g-r > 45) & (b-r > 45)) if goal else ((r-b > 70) & (r-g > 15))
    v, u = np.nonzero(mask)
    if len(u) < 30:
        raise ValueError("insufficient visual support")
    T = np.asarray(frame["world_T_camera"])
    rays = np.stack((u,v,np.ones_like(u)),-1) @ np.linalg.inv(frame["K"]).T
    rays = rays @ T[:3,:3].T
    h = .0003 if goal else np.median(boxes[:,5])
    xy = T[:2,3] + rays[:,:2] * ((h-T[2,3])/rays[:,2:3])
    if region:
        # Axis-aligned square. Infer its width from the visible cyan sides.
        lower, upper = xy.min(0), xy.max(0)
        center = [.5*(lower[0]+upper[0]), upper[1]-.5*(upper[0]-lower[0])]
        return np.r_[center-.5*(boxes[:,:2].min(0)+boxes[:,3:5].max(0)),0.]
    # Bottom of the cyan silhouette can be occluded by the object.
    candidates = []
    for yaw in np.linspace(-.75, .75, 151):
        local = xy @ rotation(yaw)
        top = np.max(local[:,1])
        edge = local[local[:,1] >= top-.006,0]
        candidates.append((len(edge), np.ptp(edge), -abs(yaw), yaw, edge, top))
    _, width, _, yaw, edge, top = max(candidates, key=lambda x:x[:3])
    if width < .06:
        raise ValueError("truncated contour")
    anchor = max(boxes, key=lambda b:b[4])
    pos = np.array([.5*(edge.min()+edge.max()-anchor[0]-anchor[3]), top-anchor[4]])
    return np.r_[rotation(yaw)@pos, yaw]


def forecast(model, state, a, b, steps):
    """MuJoCo with the observed pose and prescribed tool position and velocity."""
    d = mj.MjData(model)
    d.qpos[:2] = state[:2]
    d.qpos[3:7] = [np.cos(state[2]/2), 0., 0., np.sin(state[2]/2)]
    n = round(.001*steps/model.opt.timestep)
    speed = (b-a)/(n*model.opt.timestep)
    for xy in np.linspace(a, b, n, endpoint=False):
        d.qpos[-3:-1] = xy
        d.qpos[-1] = .029
        d.qvel[-3:-1] = speed
        d.qvel[-1] = 0.
        mj.mj_step(model,d)
    if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
        raise ValueError("invalid simulated rollout")
    w,x,y,z = d.qpos[3:7]
    return np.r_[d.qpos[:2], np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))]


def plan(model, boxes, state, goal, fraction):
    bottom = min(boxes, key=lambda b:b[1])
    delta = goal[:2]-state[:2]
    if delta[1] < .018:
        raise ValueError("outside forward push range")
    horizon = int(1000*(delta[1]+.025)/.091)
    options = []
    for dx in (-.012,-.006,0.,.006,.012):
        anchor = np.array([.5*(bottom[0]+bottom[3])+dx,bottom[1]-.012])
        contact = state[:2]+rotation(state[2])@anchor
        a = contact - [0.,.022]
        for lateral in (-.012,0.,.012):
            b = contact + [np.clip(delta[0]*.6+lateral, -.025, .025), delta[1]]
            if np.max(np.abs([a,b])) > .21:
                continue
            pred = forecast(model,state,a,b,horizon)
            cost = np.linalg.norm(pred[:2]-goal[:2])+.095*abs(pred[2]-goal[2])
            options.append(dict(a=a.tolist(), b=b.tolist(), prediction=pred.tolist(), cost_m=float(cost)))
    if not options:
        raise ValueError("outside workspace")
    best = min(options,key=lambda o:o["cost_m"])
    a,b = np.array(best["a"]),np.array(best["b"])
    portion = (.022+fraction*delta[1])/(.022+delta[1])
    end = a+portion*(b-a)
    points = [(950, [*a,.13]), (900, [*a,.029]), (round(portion*horizon), [*end,.029]),
              (900, [*end,.13]), (1500, [0.,-.16,.19])]
    action = dict(op="trajectory", latest=True, level="L1", waypoints=[dict(steps=n,target=p) for n,p in points])
    return action, dict(state=state.tolist(),goal=goal.tolist(),options=options,
                        selected=options.index(best), fraction=fraction)


def lateral(model, boxes, state, goal):
    """Plan a separate horizontal approach to the observed lower stem."""
    stem = min(boxes, key=lambda b:b[1])
    direction = np.sign(goal[0]-state[0])
    x = (stem[0] if direction > 0 else stem[3])-direction*.012
    delta = abs(goal[0]-state[0])
    options = []
    for y in np.linspace(stem[1]+.028, stem[4]-.03, 5):
        contact = state[:2]+rotation(state[2])@[x,y]
        a = contact-[direction*.025,0.]
        for adjust in (-.006,.004,.014):
            b = contact+[direction*(delta+adjust),0.]
            if np.max(np.abs([a,b])) > .21:
                continue
            ticks = round(1000*np.linalg.norm(b-a)/.085)
            prediction = forecast(model,state,a,b,ticks)
            cost = abs(prediction[0]-goal[0])+.065*abs(prediction[2]-goal[2])
            options.append(dict(a=a.tolist(), b=b.tolist(), prediction=prediction.tolist(),
                                ticks=ticks, cost_m=float(cost)))
    if not options:
        raise ValueError("outside workspace")
    best = min(options,key=lambda o:o["cost_m"])
    a,b = best["a"],best["b"]
    points = [(1500, [*a,.13]), (900, [*a,.029]), (best["ticks"], [*b,.029]),
              (900, [*b,.13]), (1500, [0.,-.16,.19])]
    action = dict(op="trajectory", latest=True, level="L1", waypoints=[dict(steps=n,target=p) for n,p in points])
    return action, dict(state=state.tolist(),goal=goal.tolist(),options=options,
                        selected=options.index(best), lateral=True)


def run():
    config = json.loads(Path("controller.json").read_text())
    model = mj.MjModel.from_binary_path("estimate.mjb")
    boxes = np.asarray(config["boxes"])
    goal = None
    pushes = 0
    for line in sys.stdin:
        packet = json.loads(line)
        reply = packet["observation"]
        region = packet["task"]["task"] == "region"
        cmd = dict(op="end_attempt", reason="stopped")
        if pushes < config["pushes"]:
            if "samples" in reply:
                cmd = dict(op="sense")
            else:
                start = time.monotonic()
                frame = reply["top"]
                try:
                    state = locate(frame, boxes)
                    if goal is None:
                        goal = locate(frame, boxes, True, region)
                    replan = pushes+1<config["pushes"]
                    if replan and abs(goal[0]-state[0]) > (.029 if region else .016):
                        cmd, info = lateral(model, boxes, state, goal)
                    else:
                        cmd, info = plan(model, boxes, state, goal, .56 if replan else 1.)
                    pushes += 1
                except ValueError as exc:
                    info = dict(error=str(exc))
                cmd["diagnostics"] = dict(**info, time_s=frame["time_s"], planning_s=time.monotonic()-start)
        print(json.dumps(cmd,allow_nan=False),flush=True)


if __name__ == "__main__":
    run()
