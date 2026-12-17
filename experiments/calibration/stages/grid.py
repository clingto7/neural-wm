"""New intervention rollouts from frozen gsplat/MJX calibration, no image fitting."""
import json
from pathlib import Path
import sys
import hashlib
import numpy as np
from actions import ACTIONS

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from spin_probe import dynamics, jnp, SHOTS


def load(path):
    return json.loads(path.read_text())


def errors(q, target):
    delta = q[:,:3]-target[:,:3]
    speed = np.diff(delta,axis=0)*30
    dot = (q[:,3:]*target[:,3:]).sum(-1)
    dot /= np.linalg.norm(q[:,3:],axis=-1)*np.linalg.norm(target[:,3:],axis=-1)
    return dict(cm=100*np.sqrt(np.mean(np.sum(delta**2,axis=1))),
                vel_m_s=np.sqrt(np.mean(np.sum(speed**2,axis=1))),
                degrees=np.degrees(2*np.arccos(np.clip(abs(dot),0,1))).mean(),
                vertical_cm=100*np.sqrt(np.mean(delta[:,2]**2)))


def run(archive,out):
    inputs = {k:archive/k/'fit.json' for k in ('spin','wide','gated')}
    fits = {k:load(path) for k,path in inputs.items()}
    for item in fits.values():
        for log in item['logs'].values():
            assert [r[0] for r in log]==[15]*22+[23]*12+[31]*12
    a,b = fits['spin']['params'],fits['wide']['params']
    assert a['C']==a['A'] and b['P']==b['S']
    params = dict(initial=[110.,.006,9.81,40000.,.18], S=b['S'],J=b['J'],K=b['K'],
                  gated=fits['gated']['params']['J'],C=a['C'], D=a['D'])
    sim,_ = dynamics()

    def predict(p,h,v):
        q = np.asarray(sim(jnp.array(p),float(h),float(v)))
        assert q.dtype==np.float64 and q.shape==(31,7) and np.isfinite(q).all()
        return q

    grid = out/'grid'
    parity = {}
    for case in ('train','slow','roll'):
        np.testing.assert_array_equal(load(grid/f'verify_{case}.json'),
                                      load(archive/'spin'/f'{case}.json'))
        h,v,_ = SHOTS[case]
        assert (h,v) not in ACTIONS.values()
        for tag,p in params.items():
            src = 'spin' if tag in ('initial','C','D') else 'gated' if tag=='gated' else 'wide'
            mode = 'J' if tag=='gated' else tag
            orig = np.load(archive/src/f'{case}-{mode}.npy')
            diff = float(abs(predict(p,h,v)-orig).max())
            parity[f'{tag}_{case}'] = diff
            assert diff<1e-6,(tag,case,diff)
    print('control parity',max(parity.values()),flush=True)
    # Evaluation only. Isolate gravity/contact interaction with no refitting.
    for name in ['S','K']:
        params[name+'_fixed_g'] = [*params[name][:2],9.81,*params[name][3:]]
    trajectories,metrics = {},{}
    for key,(h,v) in ACTIONS.items():
        ref = np.asarray(load(grid/f'{key}.json'))
        metrics[key] = {}
        for tag,p in params.items():
            q = predict(p,h,v)
            trajectories[f'{key}_{tag}'] = q
            metrics[key][tag] = errors(q,ref)
    summary = {}
    for tag in params:
        rows = [r[tag] for r in metrics.values()]
        avg = {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
        avg['by_height'] = {str(h):float(np.mean([metrics[k][tag]['cm'] for k,(g,v)
                            in ACTIONS.items() if h==g])) for h in sorted({g for g,v in ACTIONS.values()})}
        summary[tag] = avg
        print(tag,avg)
    hashes = {k:hashlib.sha256(f.read_bytes()).hexdigest() for k,f in inputs.items()}
    report = dict(actions=ACTIONS,params=params,parity=parity,sha256=hashes,summary=summary,metrics=metrics)
    np.savez_compressed(out/'rollouts.npz',**trajectories)
    (out/'grid.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
