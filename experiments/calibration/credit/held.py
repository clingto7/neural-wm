"""Offline-only scoring. Run after choose.py writes all selections."""
import json
from pathlib import Path
import sys
import numpy as np
from choose import project, SHOTS, dynamics, j
from actions import ACTIONS
from stages.actions import ACTIONS as PREVIOUS
from spin_probe import jax


def read(path):
    return json.loads(path.read_text())


def score(archive,out):
    info = read(out/'choices.json')
    grid = out/'grid'
    assert len(set(ACTIONS.values()))==40
    assert set(ACTIONS.values()).isdisjoint(set(PREVIOUS.values())|{v[:2] for v in SHOTS.values()})
    sim,_ = dynamics()
    params = {**info['archive'],**info['subset'],'initial':[110.,.006,9.81,40000.,.18]}
    vec = j.array(list(params.values()))
    run = jax.jit(jax.vmap(sim,in_axes=(0,None,None)))
    def roll(h,v):
        q = np.asarray(run(vec,float(h),float(v)))
        assert q.shape==(len(params),31,7) and np.isfinite(q).all() and q.dtype==np.float64
        return q

    compare = {}
    for case in ('train','slow','roll'):
        h,v,eye = SHOTS[case]
        truth = np.asarray(read(grid/f'verify_{case}.json'))
        np.testing.assert_array_equal(truth,read(archive/f'spin/{case}.json'))
        pred = roll(h,v)
        for t,q in zip(info['archive'],pred):
            old = np.load(archive/f'wide/{case}-{t}.npy')
            diff = float(abs(q-old).max())
            assert diff<1.e-6
            compare[case+t] = diff
        for label in ('A','B'):
            if info[label]['shot']==case:
                d = project(truth[:,:3],eye)-info['tracks'][label]
                compare[label+'_track_px'] = float(np.sqrt((d*d).sum(1).mean()))
    target = np.stack([read(grid/(k+'.json')) for k in ACTIONS])
    prediction = np.stack([roll(h,v) for h,v in ACTIONS.values()],1)
    delta = prediction[:,:,:,:3]-target[None,:,:,:3]
    cm = 100*np.sqrt((delta**2).sum(-1).mean(-1))
    vel = 30*np.sqrt((np.diff(delta,axis=2)**2).sum(-1).mean(-1))
    angles = np.abs((prediction[:,:,:,3:]*target[None,:,:,3:]).sum(-1))
    norms = np.linalg.norm(prediction[:,:,:,3:],axis=-1)*np.linalg.norm(target[None,:,:,3:],axis=-1)
    deg = np.degrees(2*np.arccos(np.clip(angles/norms,0,1))).mean(-1)
    np.savez_compressed(out/'held.npz',target=target,prediction=prediction,
                        tags=list(params),actions=list(ACTIONS),cm=cm,vel=vel,deg=deg)
    stats = {}
    base = cm[list(params).index('J')]
    for name,e,s,r in zip(params,cm,vel,deg):
        stats[name] = dict(cm=e.mean(),speed_m_s=s.mean(),degrees=r.mean(),
                           worse_than_J=int((e>base+1.e-6).sum()),
                           by_gap=e.reshape(-1,5).mean(1).tolist())
        print(name,round(e.mean(),4),round(s.mean(),4),round(r.mean(),3),stats[name]['worse_than_J'])
    # Matched contrasts across all other subsets, with mass fixed.
    effects = {}
    for i,name in enumerate(info['order'][:4]):
        pairs = [(k,k[:i]+'1'+k[i+1:]) for k in info['subset'] if k[i]=='0']
        vals = [stats[b]['cm']-stats[a]['cm'] for a,b in pairs]
        effects[name] = dict(mean_cm=np.mean(vals),min_cm=min(vals),max_cm=max(vals),
                             with_others_cm=vals[-1],alone_cm=vals[0])
    result = dict(controls=compare,actions=ACTIONS,summary=stats,effects=effects)
    (out/'held.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    score(*map(Path,sys.argv[1:]))
