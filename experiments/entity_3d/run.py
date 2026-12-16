"""A3 v1. From experiments/entity_3d on Mac, Python 3.11, PyTorch 2.6.0 CPU,
MuJoCo 4.1.0, NumPy 2.4.6, SciPy 1.17.1.
py=$HOME/Documents/tmp/wm4c/mj/bin/python
out=$HOME/Documents/tmp/neural-wm-a3-v1
"$py" -B run.py "$out" --test

Each impulse starts from rest. World xyz (m), impulse (N s). Calibration RGB
frames 1-5 at 50 Hz from three views. Held-out 1-5 and 6-20 scored separately.
Initial xyz, appearance and uniform radii known. Unexcited groups use default
mass per sphere. Dynamics fit uses free flight. Final MuJoCo replays use fixed
contact parameters identical to the reference. Contact depth is sampled only
at camera times. No reference labels or trajectories enter either fit.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
import torch
import scene
from physics import fit,partition,hit,tensor,M0

def estimate(g,act,rgb):
    w,_,loss = fit(g,act,rgb)
    labels = partition(g,act,w)
    _,masses,hardloss = fit(g,act,rgb,steps=40,groups=labels)
    one = np.zeros(len(g),dtype=int)
    _,single,_ = fit(g,act,rgb,steps=40,groups=one)
    naive = np.arange(len(g))
    prefix = partition(g,act[:2],fit(g,act[:2],rgb[:2])[0])
    stop = partition(g,act,fit(g,act,rgb,detach=True)[0])
    _,sm,_ = fit(g,act,rgb,steps=40,groups=stop)
    return dict(initial=(one,[M0]),mass=(one,single),separate=(naive,np.full(len(g),M0)),
                structure=(labels,np.full(len(masses),M0)),stop=(stop,sm),joint=(labels,masses)),w,loss,hardloss,prefix

def same(a):
    return a[:,None]==a[None,:]

def run(seed,k,out):
    truth,mu = scene.world(seed,k)
    act = scene.actions()
    refs,depth = scene.simulate(scene.X,truth,mu,act)
    rgb = scene.video(refs,seed)
    g,perm = scene.inputs(seed)
    t = time.perf_counter()
    candidates,w,loss,hardloss,prefix = estimate(g,act,rgb)
    row = dict(seed=seed,k=k,seconds=time.perf_counter()-t,loss=loss,hardloss=hardloss,
               train_contact_mm=float(depth.max()*1e3),prefix_count=int(prefix.max()+1))
    # Freeze all variants before generating held-out data or inspecting truth.
    test = scene.actions(1)
    ref,contacts = scene.simulate(scene.X,truth,mu,test,20)
    ref = ref[:,:,perm]
    target = truth[perm]
    driven = np.unique(target[hit(tensor(g[:,:3]),tensor(act)).numpy()])
    row.update(driven=len(driven),labels=target.tolist(),mass=mu.tolist(),
               ref_contact_mm=float(contacts.max()*1e3))
    saved = dict(g=g,w=w,video=rgb,ref=ref,train=act,test=test,truth=target)
    for name,(labels,m) in candidates.items():
        path,d = scene.simulate(g[:,:3],labels,m,test,20)
        error = path-ref
        def rms(x):
            return np.sqrt(np.mean(np.sum(x*x,axis=-1),axis=(1,2))).tolist()
        pairs = np.triu_indices(len(labels),1)
        good = (same(labels)==same(target))[pairs]
        row[name] = dict(count=int(max(labels)+1),labels=labels.tolist(),unit=np.array(m).tolist(),
            pair=float(good.mean()),exact=bool(good.all()),
            air_cm=rms(error[:,:5]*100),late_cm=rms(error[:,5:]*100),
            speed=rms(np.diff(error[:,:5],axis=1)*50),contact_mm=(d*1e3).tolist(),
            mass_mae_g=float(np.mean(abs(np.array(m)[labels]-mu[target]))*1e3))
        saved[name] = path
        saved[name+'_ids'] = labels
    np.savez_compressed(out/f'{seed}-{k}.npz',**saved)
    return row

if __name__=='__main__':
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--test',action='store_true')
    args = parser.parse_args()
    root = args.out/('test' if args.test else 'dev')
    root.mkdir(exist_ok=True,parents=True)
    rows = []
    for seed in (range(3100,3108) if args.test else [4,5]):
        for k in range(1,5):
            row = run(seed,k,root)
            rows.append(row)
            j = row['joint']
            print(seed,k,row['driven'],j['count'],j['exact'],
                  np.round([np.mean(j['air_cm']),np.mean(j['late_cm']),row['seconds']],3),flush=True)
        (root/'scores.json').write_text(json.dumps(rows,allow_nan=False,indent=2))
