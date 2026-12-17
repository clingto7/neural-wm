"""New, offline-only paired tests of the coverage ablation."""
import json
from pathlib import Path
import sys
import numpy as np
from paired import MASS,rollout,rms,solver


def fixture():
    rng = np.random.default_rng(617)
    actions,refs = [],[]
    for _ in range(12):
        angle = rng.uniform(0,2*np.pi)
        speed = rng.uniform(.35,.98)
        v = np.array([speed*np.cos(angle),speed*np.sin(angle),rng.uniform(-1.,1.)])
        for kind,u in [('velocity_m_s',v),('impulse_N_s',MASS*v)]:
            action = dict(kind=kind,vector=u.tolist())
            actions.append(action)
            refs.append(rollout(**action)[0][:,:3])
        np.testing.assert_allclose(refs[-1],refs[-2],atol=1.e-9,rtol=0.)
    return actions,np.stack(refs)


def main(out):
    def load(name):
        return json.loads((out/f'{name}.json').read_text())
    rows = load('coverage')
    previous = load('evaluation')
    for case,row in rows.items():
        assert 0<row['mask_fraction']<1
        assert [s['step'] for s in row['log']]==list(range(0,65,4))
        for k,index in row['picks'].items():
            assert index==min(row['log'],key=lambda s:s['errors'][k])['step']
        old = load(case)['joint']['log']
        row['max_replay_delta'] = float(np.max(np.abs(
            np.array([s['p'] for s in row['log'][1:]])-np.array([s['physical'] for s in old]))))
        assert row['max_replay_delta']<.001
    actions,ref = fixture()
    run = solver()
    cache = {}
    def evaluate(p):
        if tuple(p) not in cache:
            pred = np.stack([run(np.array(p),a)[0][:,:3] for a in actions])
            error = rms(pred-ref)
            cache[tuple(p)] = dict(cm=error.mean(),errors=error.tolist())
        return cache[tuple(p)]
    scores = {}
    for case,row in rows.items():
        stats = scores[case] = {}
        for k,index in row['picks'].items():
            stats[k] = dict(step=index,**evaluate(row['log'][index//4]['p']))
        for k in ('joint32','joint64','stop','adaptive'):
            sel = previous[case][k]
            stats[k] = dict(step=sel['step'],**evaluate(sel['parameters']))
        print(case, {k:(z['step'],round(z['cm'],4)) for k,z in stats.items()},flush=True)
    means = {k:float(np.mean([z[k]['cm'] for case,z in scores.items() if case!='registered']))
             for k in scores['clean']}
    print('five uncorrected conditions',means)
    output = dict(actions=actions,results=scores,means=means,
                  max_replay_delta=max(row['max_replay_delta'] for row in rows.values()))
    (out/'probe.json').write_text(json.dumps(output,indent=2,allow_nan=False))


if __name__=='__main__':
    main(Path(sys.argv[1]))
