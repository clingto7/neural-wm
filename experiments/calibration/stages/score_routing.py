"""6G offline evaluation only. Freeze all estimators before generating new actions."""
import json
from pathlib import Path
import sys

import numpy as np

from contact_scan import native, native_model, variations
from routing import CASES, MODES, SCALE, solver
from paired import MASS, rollout, rms


def read(path):
    return json.loads(path.read_text())


def verify(rows, mode):
    assert len(rows) == 64
    p = np.array([.3, 8.7])
    m = v = np.zeros(2)
    splits = {}
    for i,x in enumerate(rows):
        np.testing.assert_allclose(p, x['before'], atol=1e-11, rtol=0)
        g = np.array(x['grad'][mode.split('_')[1]])
        m, v = .9*m+.1*g, .999*v+.001*g*g
        d = .065*(m/(1-.9**(i+1)))/((v/(1-.999**(i+1)))**.5+1e-8)
        p = np.clip(p-d*SCALE.numpy(), [.15, 5.7], [.45, 11.7])
        if 'low' in x['grad']:
            loss = x['mse']
            f,l,c = (np.array(x['grad'][k]) for k in ('full','low','mask'))
            np.testing.assert_allclose(f, l+c, atol=2e-8, rtol=2e-4)
            np.testing.assert_allclose(loss['full'], loss['low']+loss['mask'], rtol=1e-6)
            splits[i] = dict(sse=loss['low']/loss['full'], projection=l@f/(f@f),
                             norm_ratio=np.linalg.norm(l)/np.linalg.norm(f))
    np.testing.assert_allclose(p, rows[-1]['after'], atol=1e-11, rtol=0)
    assert len(splits) == (6 if mode.endswith('full') else 0)
    return splits


def freeze(out, six_d, six_f, cases):
    audit, frozen, diffs = {}, {}, []
    for case in cases:
        old = read(six_f/'evaluation.json')[case]
        runs = {mode: read(out/f'{case}_{mode}.json') for mode in MODES}
        audit[case] = {k: verify(v,k) for k,v in runs.items()}
        for mode, key in [('P_mask','mask'), ('P_fill','fill'), ('J_fill','fill')]:
            other = runs[mode[0]+'_full'][0]['grad'][key]
            np.testing.assert_allclose(runs[mode][0]['grad'][key], other, atol=2e-8)
        frozen[case] = {}
        for mode,rows in runs.items():
            p = np.asarray([r['after'] for r in rows])
            frozen[case][mode] = dict(step32=p[31], step64=p[-1], avg16=p[-16:].mean(0))
            if mode=='J_full':
                for i in (32,64):
                    diffs.append(np.max(abs(p[i-1]-old[f'joint{i}']['parameters'])))
            if mode=='P_full' and case in ('clean','tint'):
                diffs.append(np.max(abs(p[31]-read(six_d/case/'physics.json'))))
    assert max(diffs)<1.e-3, diffs
    return frozen, audit, max(diffs)


def actions():
    rng = np.random.default_rng(6701)
    for _ in range(24):
        a = rng.uniform(0,2*np.pi)
        speed = rng.uniform(.35,.98)
        v = np.array([speed*np.cos(a),speed*np.sin(a),rng.uniform(-1.,1.)])
        yield dict(kind='velocity_m_s',vector=v.tolist())
        yield dict(kind='impulse_N_s',vector=(MASS*v).tolist())


def replay(p, acts, hz):
    model = native_model(p[0])
    results = [native(model, p[1], a, hz) for a in acts]
    return np.stack([r[0][:,:3] for r in results]), np.array([r[1][0] for r in results])


def score(est, ref, ticks, hz):
    d = est-ref
    errors = rms(d)
    pre = np.arange(31)[None,:]*(hz//30) <= ticks[:,None]
    def partial(mask):
        return float(100*np.sqrt((np.square(d).sum(-1)*mask).sum(1)/mask.sum(1)).mean())
    return dict(cm=errors.mean(), pre=partial(pre), post=partial(~pre),
                velocity=errors[::2].mean(), impulse=errors[1::2].mean(), errors=errors.tolist())


def main(out, six_d, six_f):
    frozen, audit, diff = freeze(out, six_d, six_f, CASES)
    scan = read(out/'contact.json')
    for k in ('first', 'last'):
        for stride,expected in zip((2,1),scan['scores'][k]):
            rows = scan['rows']
            actual = variations([np.mean(r['mse']) for r in rows], [r[k] for r in rows], stride)
            assert actual == expected
    acts = list(actions())
    run = solver()
    result = dict(actions=acts, audit=audit, max_replay_delta=diff, rates={})
    for hz in (960,1920):
        ref,ticks = replay([MASS,9.81], acts, hz)
        np.testing.assert_allclose(ref[::2],ref[1::2],atol=1e-9,rtol=0)
        if hz==960:
            for i,a in enumerate(acts):
                q,hits = rollout(**a)
                np.testing.assert_allclose(q[:,:3],ref[i],atol=1e-9,rtol=0)
                assert ticks[i] == hits[0]
        scores = {}
        rate = result['rates'][hz] = dict(first_ticks=ticks.tolist(), scores=scores)
        for case,group in frozen.items():
            scores[case] = {}
            for mode,choices in group.items():
                stats = scores[case][mode] = {}
                for key,p in choices.items():
                    est,t = replay(p, acts, hz)
                    if hz==960:
                        for i in (0,1):
                            q,_ = run(p,acts[i])
                            np.testing.assert_allclose(est[i],q[:,:3],atol=1e-7,rtol=0)
                    stats[key] = dict(p=p.tolist(), first_ticks=t.tolist(), **score(est,ref,ticks,hz))
            print(hz,case,{k: [round(x['cm'],3) for x in v.values()]
                           for k,v in scores[case].items()},flush=True)
        rate['means'] = {m: {key: {field: np.mean([scores[c][m][key][field] for c in CASES])
                                   for field in ('cm','pre','post','velocity','impulse')}
                             for key in ('step32','step64','avg16')} for m in MODES}
    (out/'scores.json').write_text(json.dumps(result,allow_nan=False))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
