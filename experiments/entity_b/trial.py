"""Entity B v1. Run from experiments/entity_b on the Mac.
py=$HOME/Documents/tmp/wm4c/mj/bin/python
out=$HOME/Documents/tmp/neural-wm-entity-b-v1/blind
"$py" -B check.py
"$py" -B trial.py "$out" --blind --first 800 --n 32 --support "$HOME/Documents/tmp/wm4c/support"
python3 -B replay.py "$out"

NumPy 2.4.6, SciPy 1.17.1, MuJoCo 4.1.0. Replay uses system Python, Pillow
11.3.0 and ffmpeg. Development seeds 10-17 and 300-331, final 800-831.
Each row in metrics.json lists geometry only, after lift with rectangular
scanline votes, after lift with raw bounds. Actions ordered as DEV or BLIND
in world N s. Reset to initial pose and rest before each. Probe displacement
errors measured in world coordinates at frames 0-60 (100 Hz), equal weight
over two material points, then average per-action RMSE over actions and seeds.
Speed is finite difference in m/s. Penetration is maximum negative MuJoCo
contact distance per rollout, not an event inferred from a velocity change.
mismatch_cm changes only reference density and friction. RGB-D is a single
overhead layer. The plane extends indefinitely. No observed support holes,
sidewalls or object bottoms are recovered by this model. Blender transfer
uses only raw RGB and depth 0-3, not saved maps, masks or trajectories.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from estimate import reconstruct, infer, render, project
from dynamics import simulate

PITCH = .004
SHAPE = (150,200)
V,U = np.indices(SHAPE)
X,Y = (U+.5-100)*PITCH,(75-V-.5)*PITCH


def capture(seed,gap,joined,noise,lift):
    rng = np.random.default_rng(seed)
    x,y = rng.uniform(-.018,.018,2)
    a,b,w,h = rng.uniform([.072,.075,.082,.046],[.121,.119,.128,.077])
    floor = rng.uniform(.53,.82)
    l = (X>=x-a)&(X<x)&(abs(Y-y)<w/2)
    r = (X>=x+gap)&(X<x+gap+b)&(abs(Y-y)<w/2)
    target = l|r if joined else l
    # Uniform albedo across seam. Depth generated directly from optical surfaces.
    rgb = np.where((l|r)[...,None],[.95,.60,.27],[.18,.27,.34])
    rgb += rng.normal(0,.012,rgb.shape)
    z = floor+h*(l|r)
    frames = []
    for frame in [z,z+target*lift]:
        obs = frame+rng.normal(0,noise,SHAPE)
        if noise:
            obs[rng.random(SHAPE)<.05] = np.nan
        frames.append(obs)
    # Private: only used for reference simulation and metrics.
    boxes = np.array([[x-a/2,y,floor+h/2,a/2,w/2,h/2],
                      [x+gap+b/2,y,floor+h/2,b/2,w/2,h/2]])
    probes = boxes[:,:3].copy()
    if joined:
        boxes = np.array([[x+(b-a)/2,y,floor+h/2,(a+b)/2,w/2,h/2]])
    return (rgb,*frames),(floor,boxes,probes,target)


def track(trace,boxes,points):
    idx = np.argmin(np.max(abs(points[:,None]-boxes[None,:,:3])/boxes[None,:,3:],axis=-1),axis=1)
    pose = trace[:,idx]
    return pose[:,:,:3]+np.einsum('tpij,pj->tpi',pose[:,:,3:].reshape(len(trace),-1,3,3),
                                  points-boxes[idx,:3])


DEV = ([0,.115,0],[-.086,-.063,0],[.105,.035,0])
BLIND = ([-.04,.127,0],[.098,-.072,0],[-.115,.012,0])


def run_case(seed,case,out,save,actions=DEV):
    gap,joined,noise,lift = case
    (rgb,z,current),private = capture(seed,*case)
    g = reconstruct(rgb,z,PITCH)
    estimates,timings = [],[]
    for obs,robust in [(None,True),(current,True),(current,False)]:
        start = time.perf_counter()
        estimates.append(infer(g,SHAPE,PITCH,obs,robust))
        timings.append((time.perf_counter()-start)*1000)
    # Only after both snapshots freeze: issue a spatial action and open labels.
    floor,truth,probes,target = private
    point = np.array([-.048,0,estimates[0][0]+.026])
    rows,cols = project(g,SHAPE,PITCH)
    mask = target[rows,cols]
    details = []
    for j,(base,boxes,owner,flags) in enumerate(estimates):
        hit = np.where((np.abs(boxes[:,:3]-point)<=boxes[:,3:]).all(axis=1))[0]
        if len(hit)!=1:
            raise ValueError('Ambiguous probe')
        selected = owner==hit[0]
        details.append(dict(iou=(mask&selected).sum()/(mask|selected).sum(),
                            extra=(~mask&selected).sum()/selected.sum(),
                            count=len(boxes),active=int(flags.sum()),ms=timings[j]))
    for k,impulse in enumerate(actions):
        ref,ref_depth = simulate(floor,truth,point,impulse)
        unknown = np.random.default_rng(seed+10000)
        alt,_ = simulate(floor,truth,point,impulse,unknown.uniform(300,550),unknown.uniform(.17,.36))
        alt_true = track(alt,truth,probes)
        true = track(ref,truth,probes)
        traces = []
        for j,(base,boxes,owner,flags) in enumerate(estimates):
            trace,depth = simulate(base,boxes,point,impulse)
            pred = track(trace,boxes,probes)
            traces.append(trace)
            delta = pred-true
            def rms(d):
                return np.sqrt(np.mean(np.sum(d*d,axis=-1)))
            for key,val in dict(mismatch_cm=rms(pred-alt_true)*100,cm=rms(delta)*100,left_cm=rms(delta[:,0])*100,
                                right_cm=rms(delta[:,1])*100,
                                speed=rms(np.diff(delta,axis=0)*100),penetration_mm=depth,
                                ref_mm=ref_depth).items():
                details[j].setdefault(key,[]).append(float(val))
        if save and k==0:
            np.savez(out/'example.npz',g=g,shape=SHAPE,pitch=PITCH,current=current,
                     initial=render(g,SHAPE,PITCH),before=traces[0],after=traces[1],
                     before_id=estimates[0][2],after_id=estimates[1][2],ref=ref,
                     labels=mask,point=point,truth=truth,proxies=estimates[1][1])
    return details


def transfer(root,out):
    def read(i):
        z = 2.4-np.load(root/f'z{i}.npy').astype(float)
        rgb = np.frombuffer(subprocess.check_output(['ffmpeg','-loglevel','error','-i',
            str(root/f'rgb{i}.png'),'-f','rawvideo','-pix_fmt','rgb24','-']),np.uint8)
        return rgb.reshape(*z.shape,3)/255,z
    rgb,z = read(0)
    results = []
    for i in range(1,4):
        next_rgb,current = read(i)
        g = reconstruct(rgb,z,.005)
        base,boxes,ids,flags = infer(g,z.shape,.005,current,robust=False)
        selected = np.isin(ids,np.flatnonzero(flags))
        results.append(dict(frame=i,plane_m=base,parts=len(boxes),moved=boxes[flags].tolist(),
                            samples=int(selected.sum())))
        marked = g.copy()
        marked[selected,3:6] = [1,.15,.04]
        np.savez(out/f'blender{i}.npz',raw=render(g,z.shape,.005),
                 detected=render(marked,z.shape,.005),observed=next_rgb)
        rgb,z = next_rgb,current
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--support',type=Path)
    parser.add_argument('--blind',action='store_true')
    parser.add_argument('--first',type=int,default=300)
    parser.add_argument('--n',type=int,default=20)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    cases = dict(touch=(0,False,0,.06),joined=(0,True,0,.06),gap=(.024,False,0,.06),
                 noisy=(0,False,.002,.06),small=(0,False,0,.008))
    results = {}
    for name,case in cases.items():
        rows = [run_case(s,case,args.out,name=='touch' and s==args.first,BLIND if args.blind else DEV)
                for s in range(args.first,args.first+args.n)]
        results[name] = rows
        for j in (0,1,2):
            print(name,j,{k:round(float(np.mean([r[j][k] for r in rows])),4) for k in rows[0][j]})
    if args.support:
        results['blender'] = transfer(args.support,args.out)
        print(results['blender'])
    results['args'] = [args.first,args.n,args.blind]
    (args.out/'metrics.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
