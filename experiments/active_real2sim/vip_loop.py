"""VIP-inspired continuous trial. Calibrated vision, one probe, up to two task pushes."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from geometry import MeshAsset
from panda import HOME, ik
from push_task import planar, error
from vip_push import BLOCK, center
from vip_scan import rig, calibration

READY = np.array([0.,-.16,.125])
HYP = [(mu,(x,y)) for mu in (.23,.37) for x,y in
       ((-.07,.075),(0.,.075),(.07,.075),(0.,-.07),(0.,0.))]
PROBE = [(x,0.,.055) for x in (-.018,0.,.018)]
TASK = [(x,dx,dy) for x in (-.018,0.,.018) for dx in (-.026,0.,.026) for dy in (.066,.112)]


def scenes(seed=161):
    rng = np.random.default_rng(seed)
    for side in (-1,1,0):
        weight = (side*rng.uniform(.04,.085),rng.uniform(.066,.084)) if side else (
            rng.uniform(-.009,.009),rng.uniform(-.085,-.035))
        x,y,a = rng.uniform([-.02,-.015,-5],[.02,.015,5])
        goal = [1000*x+rng.uniform(-15,15),1000*y+rng.uniform(100,135),a+rng.uniform(-18,18)]
        yield weight,rng.uniform(.21,.39),(x,y,a),goal


def pose7(initial):
    x,y,a = initial
    return np.array([x,y,.02,np.cos(np.radians(a)/2),0.,0.,np.sin(np.radians(a)/2)])


def waypoints(pose,action):
    if len(action)==3:
        x,dx,dy = action
        y = -.13
    else:
        x,y,dx,dy = action
    a = np.radians(planar(pose)[2])
    R = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    start = pose[:2]+R@[x,y]
    end = start+R@[dx,dy]
    return np.array([READY,[*start,.125],[*start,.025],[*end,.025],[*end,.125],READY])


def path_for(m,ready,pose,action):
    import mujoco as mj
    d = mj.MjData(m)
    pts = waypoints(pose,action)
    qs = [ready]
    for a,b in zip(pts,pts[1:]):
        n = max(1,int(np.ceil(np.linalg.norm(b-a)/.006)))
        for p in np.linspace(a,b,n+1)[1:]:
            q = ik(m,d,qs[-1],p)
            qs.extend(np.linspace(qs[-1],q,11)[1:])
    qs.extend(np.linspace(qs[-1],ready,61)[1:])
    qs.extend([ready]*40)
    return np.array(qs)


def make(path,shape,weight,mu,visible):
    from scene import model
    return model(mu,shape=shape,configure=lambda xml:rig(xml,path,weight,visible))


def control(m,d,a,b):
    import mujoco as mj
    mj.mj_forward(m,d)
    d.ctrl[:] = np.clip(100*(b-a)+35*(a-d.qpos[:7]),-2.6,2.6)
    d.qfrc_applied[:7] = d.qfrc_bias[:7]


def rollout(m,pose,ref,measured=None):
    import mujoco as mj
    d = mj.MjData(m)
    d.qpos[:7],d.qpos[7:] = ref[0],pose
    q = [pose]
    for k,(a,b) in enumerate(zip(ref,ref[1:])):
        if measured is not None:
            d.qpos[:7],d.qvel[:7] = measured[k,:7],measured[k,7:]
        control(m,d,a,b)
        mj.mj_step(m,d,nstep=10)
        if k%10==9:
            q.append(d.qpos[7:].copy())
    return np.stack(q)


def observe(m,d,renderer):
    import mujoco as mj
    mj.mj_forward(m,d)
    renderer.update_scene(d,camera="ceiling")
    K,eye,R = calibration(m,d,"ceiling",256)
    cam = np.eye(4)
    cam[:3,:3],cam[:3,3] = R.T,eye
    return SimpleNamespace(rgb=renderer.render().copy()[None],K=K,camera_to_world=cam)


def execute(m,d,renderer,ref):
    import mujoco as mj
    frames,joints,tcp = [],[],[]
    lift = 0.
    for k,a in enumerate(ref):
        if k%10==0:
            frames.append(observe(m,d,renderer).rgb[0])
        joints.append(np.r_[d.qpos[:7],d.qvel[:7]])
        if k==len(ref)-1:
            tcp.append(d.site("tcp").xpos.copy())
            break
        control(m,d,a,ref[k+1])
        tcp.append(d.site("tcp").xpos.copy())
        for _ in range(10):
            mj.mj_step(m,d)
            lift = max(lift,d.qpos[9]-.02)
    return np.stack(frames),np.stack(joints),np.stack(tcp),lift


def estimate(obs,asset,render):
    from visual import register
    from refine import refine
    return refine(obs,register(obs,asset),render)


def fit(sims,pose,ref,joints,frames,render):
    from visual import observed
    import torch
    target = observed(frames)
    losses = []
    for m in sims:
        q = rollout(m,pose,ref,joints)
        predicted = render(torch.as_tensor(q,device="cuda",dtype=torch.float32))
        losses.append(float((predicted-target).square().mean()))
    if not np.isfinite(losses).all():
        raise ValueError("invalid visual loss")
    return np.array(losses)


def cost(pred,goal):
    return float(np.linalg.norm(error(center(pred,BLOCK),center(goal,BLOCK))/[15,10]))


def decide(sims,ready,pose,goal,belief,probe,asset,fine):
    from second_push import disagreement
    options = PROBE if probe else TASK
    if fine and not probe:
        options = options + [(x,0.,dy) for x in (-.018,0.,.018) for dy in (.024,.038)]
    choices = []
    for action in options:
        try:
            ref = path_for(sims[0],ready,pose,action)
        except ValueError:
            continue
        if probe:
            poses = np.stack([rollout(m,pose,ref) for m in sims])
            score = -disagreement(poses,asset)
        else:
            pred = planar(rollout(sims[belief.argmin()],pose,ref)[-1])
            score = cost(pred,goal)
        choices.append((score,action,ref))
    if not choices:
        raise ValueError("no reachable candidates")
    return min(choices,key=lambda item:item[0])


def experiment(path,asset_dir,out,fine=False):
    import mujoco as mj
    from visual import TopFace
    out.mkdir(exist_ok=False)
    asset = MeshAsset.load(asset_dir)
    sims = [make(path,asset,w,mu,False) for mu,w in HYP]
    ready = ik(sims[0],mj.MjData(sims[0]),HOME,READY)
    with (out/"scores.jsonl").open("x") as f:
        for i,(weight,mu,initial,goal) in enumerate(scenes()):
            for visible in (False,True):
                tag = f"{i}-"+("vis" if visible else "hid")
                m = make(path,BLOCK,weight,mu,visible)
                d = mj.MjData(m)
                d.qpos[:7],d.qpos[7:] = ready,pose7(initial)
                belief = np.zeros(len(HYP))
                history = []
                peak = 0.
                with mj.Renderer(m,height=256,width=256) as renderer:
                    obs = observe(m,d,renderer)
                    render = TopFace(obs,asset)
                    pose = estimate(obs,asset,render)
                    stop = "budget"
                    for k in range(3):
                        score,action,ref = decide(sims,ready,pose,goal,belief,k==0,asset,fine)
                        if fine and k and score>=cost(planar(pose),goal):
                            stop = "no predicted progress"
                            break
                        start = round(d.time*1000)
                        frames,joints,tcp,lift = execute(m,d,renderer,ref)
                        peak = max(peak,lift)
                        loss = fit(sims,pose,ref,joints,frames,render)
                        belief += loss
                        obs = observe(m,d,renderer)
                        np.testing.assert_array_equal(frames[-1],obs.rgb[0])
                        np.savez_compressed(out/f"{tag}-{k}.npz",rgb=frames,joints=joints,tcp=tcp,
                                            reference=ref,K=obs.K,camera=obs.camera_to_world,start=start)
                        pose = estimate(obs,asset,render)
                        e = error(center(planar(pose),BLOCK),center(goal,BLOCK))
                        history.append(dict(action=action,score=score,loss=loss.tolist(),
                                            winner=int(belief.argmin()),observed=planar(pose).tolist(),
                                            tick=round(d.time*1000)))
                        if (e<=[7,7]).all():
                            stop = "observed goal"
                            break
                actual = planar(d.qpos[7:])
                err = error(center(actual,BLOCK),center(goal,BLOCK))
                home = np.max(abs(d.qpos[:7]-ready))
                row = dict(tag=tag,stop=stop,weight=weight,mu=mu,initial=initial,goal=goal,steps=history,
                           actual=actual.tolist(),error=err.tolist(),lift_mm=1000*peak,home_rad=home,
                           success=bool((err<=[7,7]).all() and peak<.01 and home<.01))
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
                print(tag,err,home,peak,[s["winner"] for s in history],flush=True)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    for name in ("path","asset_dir","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--fine",action="store_true")
    experiment(**vars(parser.parse_args()))
