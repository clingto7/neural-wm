"""A4 revision v1. A3 3100..3107 are retrospective. 4200..4207 are fresh.
Run from experiments/entity_a4 using ~/Documents/tmp/wm4c/mj/bin/python -B
revise.py ~/Documents/tmp/neural-wm-a4-v1 [--fresh]. Units m, kg, N s.
Six original RGB clips plus three clips on distinct probes, frames 1..5 at
50 Hz. Three other probes reserved for new evaluation, frames 1..20. Ground
contact in evaluation uses identical MuJoCo parameters. No test replay in fit.
"""
import json,sys,argparse
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'entity_3d'))
import scene
from physics import fit,partition,hit,tensor,render,M0

def actions(ids,seed,magnitude):
    rng=np.random.default_rng(seed)
    x=scene.X[ids]
    u=x-scene.CENTER+rng.normal(0,.012,x.shape)
    return np.column_stack((x+rng.uniform(-.005,.005,x.shape),
                            u/np.linalg.norm(u,axis=1,keepdims=True)*magnitude))

def proposals(g,a,w,old):
    # Local edits, no required object count. Dedupe partitions up to renumbering.
    seen=set()
    dist=np.linalg.norm(g[:,None,:3]-g[None,:,:3],axis=2)
    near=dist<1.15*np.median(np.sort(dist,axis=1)[:,1])
    def add(ids):
        key=tuple(dict.fromkeys(ids))
        y=np.array([key.index(k) for k in ids])
        if tuple(y) not in seen:
            seen.add(tuple(y))
            yield y
    yield from add(old)
    for t in [.3,.5,.7]:
        yield from add(partition(g,a,w-t+.5))
    for i,j in zip(*np.where(np.triu(near,1))):
        if old[i]!=old[j]:
            yield from add(np.where(old==old[j],old[i],old))
    for response in w[6:]:
        for group in np.unique(old):
            yield from add(np.where((old==group)&(response>.5),old.max()+1,old))

def revise(g,old,oldmass,w,a,rgb):
    nw,nm,_=fit(g,a[6:],rgb[6:])
    weights=np.vstack([w,nw])
    h=hit(tensor(g[:,:3]),tensor(a)).numpy()
    # Estimate aggregate mass from each soft response and divide by proposed size.
    # Previous per-primitive estimates are the fallback for untouched components.
    candidates=[]
    for ids in proposals(g,a,weights,old):
        m=[]
        for i in np.unique(ids):
            member=ids==i
            use=member[h[6:]]
            prior=oldmass[old[member]].mean()
            estimates=(nw.sum(1)*nm)[use]/member.sum()
            if np.array_equal(member,old==old[member][0]):
                estimates=np.append(estimates,prior)
            m.append(np.clip(np.median(estimates) if estimates.size else prior,.012,.07))
        path,_=scene.simulate(g[:,:3],ids,m,a)
        pred=render(tensor(path),tensor(g[:,3:])).numpy()
        candidates.append((float(np.mean((pred-rgb)**2)),ids))
    best=min(candidates,key=lambda x:x[0])[1]
    # Repeat local merge/split edits only while full RGB error decreases.
    first=best.copy()
    reference=min(c[0] for c in candidates)
    history=[reference]
    for _ in range(3):
        if reference<2e-5:
            break
        options=[]
        for ids in proposals(g,a,weights,best):
            if np.array_equal(ids,best):
                continue
            # Reuse the fitted per-impulse aggregates. Hard topology is tested
            # with MuJoCo using world-space actions, no camera poses from truth.
            m=[]
            unit=np.concatenate([oldmass[old[h[:6]]],nm])
            for i in np.unique(ids):
                member=ids==i
                use=member[h]
                estimates=(weights.sum(1)*unit)[use]/member.sum()
                m.append(np.clip(np.median(estimates) if estimates.size else oldmass[old[member]].mean(),.012,.07))
            path,_=scene.simulate(g[:,:3],ids,m,a)
            pred=render(tensor(path),tensor(g[:,3:])).numpy()
            options.append((float(np.mean((pred-rgb)**2)),ids))
        if not options:
            break
        score,proposal=min(options,key=lambda x:x[0])
        if score>=reference-1.e-6:
            break
        reference,best=score,proposal
        history.append(score)
    # Refit with the same nine clips for both fixed and revised partitions.
    def optimize(y):
        return fit(g,a,rgb,groups=y,steps=45)[1]
    fixed=optimize(old)
    return fixed,best,fixed if np.array_equal(best,old) else optimize(best),len(candidates),history,first

def run(seed,k,fresh):
    truth,mass=scene.world(seed,k)
    g,perm=scene.inputs(seed)
    oldact=scene.actions()
    if fresh:
        video=scene.video(scene.simulate(scene.X,truth,mass,oldact)[0],seed)
        w=fit(g,oldact,video)[0]
        old=partition(g,oldact,w)
        m=fit(g,oldact,video,groups=old,steps=40)[1]
    else:
        root=Path.home()/'Documents/tmp/neural-wm-a3-v1/test'
        with np.load(root/f'{seed}-{k}.npz') as data:
            np.testing.assert_array_equal(g,data['g'])
            w,video,old=data['w'],data['video'],data['joint_ids']
        m=fit(g,oldact,video,groups=old,steps=40)[1]
    extra=actions([3,8,7],987,.017)
    new=scene.video(scene.simulate(scene.X,truth,mass,extra)[0],seed+111)
    a=np.vstack([oldact,extra])
    fixed,best,bm,n,history,first=revise(g,old,m,w,a,np.concatenate([video,new]))
    test=actions([1,10,4],1876,.021)
    assert not set(hit(tensor(g[:,:3]),tensor(a)).tolist()) & set(hit(tensor(g[:,:3]),tensor(test)).tolist())
    ref=scene.simulate(scene.X,truth,mass,test,20)[0][:,:,perm]
    target=truth[perm]
    row=dict(history=history,first=first.tolist(),seed=seed,k=k,candidates=n,truth=target.tolist())
    for name,y,unit in [('old',old,m),('refit',old,fixed),('revision',best,bm)]:
        path=scene.simulate(g[:,:3],y,unit,test,20)[0]
        err=np.sum((path-ref)**2,axis=-1)
        def rms(z):
            return (100*np.sqrt(z.mean((1,2)))).tolist()
        row[name]=dict(count=len(unit),exact=bool(np.array_equal(y[:,None]==y,target[:,None]==target)),
                       labels=y.tolist(),air=rms(err[:,:5]),late=rms(err[:,5:]))
    return row

if __name__=='__main__':
    torch.set_num_threads(2)
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--fresh',action='store_true')
    parser.add_argument('--blind',action='store_true')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    first=5200 if args.blind else (4200 if args.fresh else 3100)
    rows=[]
    for seed in range(first,first+8):
        for k in range(1,5):
            r=run(seed,k,args.fresh or args.blind)
            rows.append(r)
            if not (r['old']['exact'] and r['revision']['exact']):
                print(seed,k,r['old']['count'],r['revision']['count'],r['revision']['exact'],flush=True)
        (args.out/f'iter-{first}.json').write_text(json.dumps(rows,allow_nan=False))
    for key in ['old','refit','revision']:
        print(key,sum(r[key]['exact'] for r in rows),*[np.mean([r[key][m] for r in rows]) for m in ['air','late']])
