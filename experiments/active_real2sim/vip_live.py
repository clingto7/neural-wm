"""One continuous target per trial. All controller inputs are visual estimates."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from geometry import MeshAsset
from panda import HOME, ik
from push_task import planar, error
from vip_loop import (HYP, READY, make, pose7, observe, execute, estimate, fit,
                      path_for, rollout, scenes)
from vip_push import BLOCK, center
from vip_scan import capture, advance


def actions(lengths):
    # Object-local rod starts and strokes in metres, indexed independently of IK.
    contacts = [(x,-.13,0,1) for x in (-.018,0,.018)]
    contacts += [(x,.13,0,-1) for x in (-.065,0,.065)]
    for sign in (-1,1):
        contacts.extend([(sign*r,y,-sign,0) for r,y in
                         ((.055,-.065),(.055,.012),(.13,.075))])
    return [(x,y,u*l,v*l) for x,y,u,v in contacts for l in lengths]


def relative(p,q):
    a = np.radians(p[2])
    R = np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    return np.r_[R@(center(q,BLOCK)-center(p,BLOCK))[:2]/15,
                 ((q[2]-p[2]+180)%360-180)/10]


def train(samples):
    """Fit per-action linear advantage over stop on relabelled local goals."""
    goals = np.random.default_rng(171).uniform([-9,-9,-6],[9,9,6],(256,3))
    X = np.column_stack((goals,np.ones(len(goals))))
    # samples: action x rollout x local xyz (yaw as third coordinate).
    gain = (goals**2).sum(1)[:,None] - (
        (goals[:,None,None,:]-samples)**2).sum(-1).mean(-1)
    return np.linalg.lstsq(X,gain,rcond=None)[0]


def paths(m,ready,pose,bank):
    for i,action in enumerate(bank):
        try:
            ref = path_for(m,ready,pose,action)
        except ValueError:
            continue
        yield i,ref


def learn(sim,ready,pose,bank,out):
    ids,samples = [],[]
    for i,ref in paths(sim,ready,pose,bank):
        end = planar(rollout(sim,pose,ref)[-1])
        ids.append(i)
        samples.append([relative(planar(pose),end)])
    if not ids:
        raise ValueError("empty training set")
    weights = train(np.array(samples))
    np.savez(out/"policy.npz",ids=ids,weights=weights,samples=samples,bank=bank)
    return ids,weights


def deploy(sim,ready,pose,goal,bank,policy):
    ids,weights = policy
    gain = np.r_[relative(planar(pose),goal),1.] @ weights
    for j in np.argsort(-gain):
        if gain[j]<=0:
            break
        try:
            return ids[j],path_for(sim,ready,pose,bank[ids[j]])
        except ValueError:
            continue
    return None


def select(sims,ready,pose,goal,bank,belief,k,out,interactive):
    choices,public = {},[]
    for i,ref in paths(sims[0],ready,pose,bank):
        models = sims if k==0 else [sims[belief.argmin()]]
        pred = np.stack([rollout(m,pose,ref) for m in models])
        ends = np.array([center(planar(p[-1]),BLOCK) for p in pred])
        spread = float(np.linalg.norm(ends.std(0)/[15,15,10]))
        choices[i] = ref
        public.append([i,*np.round(ends.mean(0),1),round(spread,2)])
    if not choices:
        raise ValueError("no reachable actions")
    packet = dict(step=k,observed=center(planar(pose),BLOCK).round(1).tolist(),
                  goal=center(goal,BLOCK).round(1).tolist(),options=public)
    (out/f"request-{k}.json").write_text(json.dumps(packet,allow_nan=False))
    if interactive:
        print(json.dumps(packet),flush=True)
        i = int(input("action id (-1 stop)> "))
        if i==-1:
            return None
    else:
        i = max(public,key=lambda row:row[-1])[0]
    return i,choices[i]


def reconstruct(out,models,reuse):
    from mesh_asset import build
    if reuse:
        for name in ("views.npz","observations.npz"):
            with np.load(out/name) as a, np.load(reuse/name) as b:
                assert set(a.files)==set(b.files)
                for key in a.files:
                    np.testing.assert_array_equal(a[key],b[key])
        return MeshAsset.load(reuse/"asset")
    for stage,weights in (("sam","sam"),("shape","hy")):
        subprocess.run([sys.executable,"-B","../mesh_world/reconstruct.py",stage,
                        out,"--weights",models/weights],check=True)
    build(out,out/"asset")
    return MeshAsset.load(out/"asset")


def run(path,models,out,reuse,interactive,trial=None):
    import mujoco as mj
    from visual import TopFace
    controlled = trial is not None and trial.mode=="operator"
    out.mkdir()
    weight,mu,_,_ = next(scenes(171))
    goal = np.array([45.,75.,-12.])
    initial = [0,0,0]
    if trial:
        from vip_suite import scenario, align, correct
        weight,mu,initial,goal = scenario(trial.index)
    m = make(path,BLOCK,weight,mu,False)
    d = mj.MjData(m)
    q = ik(m,mj.MjData(m),HOME,[0,-.16,.19])
    d.qpos[:7],d.qpos[7:] = q,pose7(initial)
    q = capture(m,d,q,out)
    asset = align(out,models,trial) if trial else reconstruct(out,models,reuse)
    sims = [make(path,asset,w,f,False) for f,w in HYP]
    ready = ik(sims[0],mj.MjData(sims[0]),HOME,READY)
    bridge = np.vstack((np.linspace(q,ready,151),[ready]*40))
    joints = [d.qpos[:7].copy()]
    for a,b in zip(bridge,bridge[1:]):
        advance(m,d,a,b)
        joints.append(d.qpos[:7].copy())
    np.savez(out/"bridge.npz",joints=joints,end=round(d.time*1000))
    probe = actions([.055])
    task = actions([.035,.055,.085,.115])
    belief = np.zeros(len(sims))
    history,peak = [],0.
    with mj.Renderer(m,height=256,width=256) as renderer:
        obs = observe(m,d,renderer)
        render = TopFace(obs,asset)
        def locate(frame):
            if trial and trial.track:
                from vip_tracker import locate as track_pose
                return track_pose(frame,asset.height,trial.reference)
            estimated = estimate(frame,asset,render)
            return correct(frame,estimated,asset.height) if trial else estimated

        pose = locate(obs)
        for k in range(4):
            bank = task if k or controlled else probe
            if trial:
                choice = trial.choose(sims,ready,pose,goal,bank,belief,k,out)
            elif interactive or not k:
                choice = select(sims,ready,pose,goal,bank,belief,k,out,interactive)
            else:
                if k==1:
                    policy = learn(sims[belief.argmin()],ready,pose,bank,out)
                choice = deploy(sims[0],ready,pose,goal,bank,policy)
            if choice is None:
                break
            i,ref = choice
            if controlled:
                trial.forecast(sims,pose,ref,belief,k,i,out)
            start = round(d.time*1000)
            frames,joints,tcp,lift = execute(m,d,renderer,ref)
            peak = max(peak,lift)
            if controlled:
                trial.pending.append((pose,ref,joints,frames,render))
                loss = None
            else:
                loss = fit(sims,pose,ref,joints,frames,render)
                belief += loss
            obs = observe(m,d,renderer)
            np.testing.assert_array_equal(frames[-1],obs.rgb[0])
            np.savez_compressed(out/f"push-{k}.npz",rgb=frames,joints=joints,tcp=tcp,
                                reference=ref,K=obs.K,camera=obs.camera_to_world,start=start)
            pose = locate(obs)
            history.append(dict(id=i,action=bank[i],loss=None if controlled else loss.tolist(),
                                winner=int(belief.argmin()) if belief.any() else None,
                                observed=planar(pose).tolist(),tick=round(d.time*1000)))
            if not interactive and (error(center(planar(pose),BLOCK),center(goal,BLOCK))<=[7,7]).all():
                break
    if controlled:
        trial.reply(pose,goal,len(history),done=True)
    elif trial and interactive:
        final = dict(done=True,observed=center(planar(pose),BLOCK).round(1).tolist(),
                     goal=center(goal,BLOCK).round(1).tolist())
        print("FINAL "+json.dumps(final,allow_nan=False),flush=True)
    actual = planar(d.qpos[7:])
    err = error(center(actual,BLOCK),center(goal,BLOCK))
    home = np.max(abs(d.qpos[:7]-ready))
    row = dict(weight=weight,mu=mu,goal=goal.tolist(),steps=history,interactive=interactive,
               actual=actual.tolist(),error=err.tolist(),lift_mm=1000*peak,home_rad=home,
               success=bool((err<=[7,7]).all() and peak<.01 and home<.01))
    if trial:
        row.update(track=trial.track,index=trial.index,mode=trial.mode,initial=initial)
    (out/"score.json").write_text(json.dumps(row,allow_nan=False))
    print(err,row["success"],[s["id"] for s in history])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for name in ("path","models","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--reuse",type=Path)
    parser.add_argument("--interactive",action="store_true")
    run(**vars(parser.parse_args()))
