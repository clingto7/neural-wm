"""6H offline tests. All choices fixed before reading an oracle trajectory."""
import json
from pathlib import Path
import sys
import numpy as np

from full_clip import METHODS, SCALE, gs
from adaptive import phase_shift
from score_routing import MASS, read, replay, rollout, score
from contact_scan import native, native_model

RUNS = dict(clean=[b+'_'+m for b in ('P','J') for m in METHODS],
            geometry=['J_raw','J_aligned'],camera=['J_raw','J_aligned'])


def verify(result,mode,act):
    rows = result['history']
    assert len(rows)==64
    p = np.array([.30,8.7])
    m = v = np.zeros(2)
    accepted = uphill = wrong = 0
    sign = {k:dict(n=0,raw=0,aligned=0) for k in ('cross','same')}
    for i,r in enumerate(rows):
        np.testing.assert_allclose(p,r['before'],atol=1e-10,rtol=0)
        if i in (0,15,31,63):
            assert native(native_model(p[0]), p[1], act)[1][0]==r['tick']
        np.testing.assert_allclose(31*r['mse'],14*r['prefix']+17*r['suffix'])
        scale = SCALE.numpy()
        g = scale*np.array(r['grad'])
        m,v = .9*m+.1*g,.999*v+.001*g*g
        delta = -.065*(m/(1-.9**(i+1)))/(np.sqrt(v/(1-.999**(i+1)))+1e-8)
        trial = np.clip(p+scale*delta, [.15,5.7],[.45,11.7])
        np.testing.assert_allclose(trial,r['proposal'],atol=1e-10,rtol=0)
        assert (r['trial'] is not None)==mode.endswith('_replay')
        ok = r['trial'] is None or r['trial']<r['mse']
        nxt = trial if ok else p
        np.testing.assert_allclose(nxt,r['after'],atol=1e-10,rtol=0)
        if mode.startswith('P_'):
            value = rows[i+1]['mse'] if i<63 else result['final_mse']
            if r['trial'] is not None:
                np.testing.assert_allclose(value,min(r['trial'],r['mse']),atol=1e-8)
            uphill += int(value>r['mse']+1e-9)
            wrong += int((value-r['mse'])*(np.array(r['grad'])@(nxt-p))<0)
            # Compare both linear predictions on the same executed, nonzero step.
            if not np.array_equal(r['before'],r['after']):
                tick = (rows[i+1]['tick'] if i<63 else
                        native(native_model(nxt[0]),nxt[1],act)[1][0])
                pool = sign['cross' if tick!=r['tick'] else 'same']
                pool['n'] += 1
                dp = np.subtract(r['after'],r['before'])
                for k in ('raw','aligned'):
                    pool[k] += int((value-r['mse'])*(np.array(r[k])@dp)<0)
        accepted += int(ok)
        p = nxt
    return dict(accepted=accepted,uphill=uphill if mode.startswith('P_') else None,
                opposite=wrong if mode.startswith('P_') else None, mse=result['final_mse'],
                sign=sign if mode.startswith('P_') else None)


def freeze(out,previous,action):
    estimates, logs = {},{}
    for case,modes in RUNS.items():
        for block in sorted(set(m[0] for m in modes)):
            old = read(previous/f'{case}_{block}_full.json')
            estimates[f'{case}_{block}_prefix'] = old[-1]['after']
        for mode in modes:
            name = case+'_'+mode
            r = read(out/f'{name}.json')
            logs[name] = verify(r,mode,action)
            estimates[name] = r['history'][-1]['after']
    return estimates,logs


def sample(seed):
    rng = np.random.default_rng(seed)
    for _ in range(24):
        angle = rng.uniform(0,2*np.pi)
        speed = rng.uniform(.35,.98)
        v = np.array([speed*np.cos(angle),speed*np.sin(angle),rng.uniform(-1.,1.)])
        for kind,u in [('velocity_m_s',v),('impulse_N_s',MASS*v)]:
            yield dict(kind=kind,vector=u.tolist())


def registration(out, room, action, frozen):
    # Follow-up on a fresh action set. No test camera, poses or labels for alignment.
    frame = gs.camera(room/'control/clip.npz','cpu')[0][0]
    still = gs.camera(room/'static/0.npz','cpu')[0]
    import torch
    shifted = torch.cat([frame[:,:1].expand(-1,4,-1), frame[:,:-4]],dim=1)
    shift = phase_shift(still,shifted)
    assert shift==(4,0)
    run = read(out/'registered_J_aligned.json')
    verify(run,'J_aligned',action)
    choices = {k:frozen[k+'_J_aligned'] for k in ('clean','camera')}
    choices['registered'] = run['history'][-1]['after']
    acts = list(sample(6803))
    rates = {}
    for hz in (960,1920):
        ref,ticks = replay([MASS,9.81],acts,hz)
        np.testing.assert_allclose(ref[::2],ref[1::2],atol=1e-9,rtol=0)
        rates[hz] = {k:score(replay(p,acts,hz)[0],ref,ticks,hz) for k,p in choices.items()}
    return dict(shift=shift,frozen=choices,actions=acts,rates=rates)


def evaluate(out,previous,room):
    action = read(room/'control/action.json')
    frozen,logs = freeze(out,previous,action)
    acts = list(sample(6801))+list(sample(6802))
    results = dict(frozen=frozen, diagnostics=logs, actions=acts, rates={})
    for hz in (960,1920):
        ref,ticks = replay([MASS,9.81],acts,hz)
        np.testing.assert_allclose(ref[::2],ref[1::2],atol=1e-9,rtol=0)
        if hz==960:
            for i,a in enumerate(acts):
                q,hits = rollout(**a)
                np.testing.assert_allclose(q[:,:3],ref[i],atol=1e-9,rtol=0)
                assert ticks[i]==hits[0]
            standard = ref,ticks
        table = results['rates'][hz] = {}
        for name,p in frozen.items():
            est,_ = replay(p,acts,hz)
            row = table[name] = score(est,ref,ticks,hz)
            row['batches'] = np.mean(np.reshape(row['errors'],(2,-1)),axis=1).tolist()
            row['fixed_ref_cm'] = score(est,*standard,960)['cm']
            print(hz,name,*(round(row[k],3) for k in ('cm','pre','post','fixed_ref_cm')),flush=True)
    results['registration'] = registration(out,room,action,frozen)
    (out/'scores.json').write_text(json.dumps(results,allow_nan=False,indent=2))


if __name__=='__main__':
    evaluate(*map(Path,sys.argv[1:]))
