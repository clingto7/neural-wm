"""CPU checks of the 6F trial design, selection trace and independent pose replay."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from adaptive import CASES, DEFAULT, blend, gs, phase_shift, setup, solver, weights


def load(path):
    return json.loads(path.read_text())


def test_inputs(root, cuda):
    initial = torch.load(cuda/'reconstruction.pt',map_location='cpu',weights_only=True)['state']
    ids = torch.from_numpy(np.load(root/'control/membership.npz')['labels']>0)
    raw = gs.camera(root/'control/clip.npz','cpu')
    still = gs.camera(root/'static/0.npz','cpu')[0]
    assert phase_shift(still,raw[0][0])==(0,0)
    assert phase_shift(still,torch.roll(still,(3,-7),(0,1)))==(-7,3)
    for key in CASES:
        state,video,shift = setup(key,initial,ids,raw,still)
        assert shift==((4,0) if key=='registered' else (0,0))
        if key=='geometry':
            assert torch.equal(state[0][~ids],initial[0][~ids])
            torch.testing.assert_close(state[0][ids,0]-initial[0][ids,0],
                                       torch.full_like(initial[0][ids,0],.010))
        if key=='stripe':
            assert ((video[0]!=raw[0]).any(-1).any(0).any(0)).sum()==24
        if key in ('clean','tint','geometry'):
            assert torch.equal(video[0],raw[0])
    # Non-overlapping directions, one negative step and one clipped to full.
    w = weights(torch.tensor([1.,-.505,-2.]),list(torch.eye(3)))
    np.testing.assert_allclose(w,[0.,.5,1.],atol=1.e-6)
    np.testing.assert_allclose(weights(torch.ones(3),list(torch.zeros(3,3))),0.)
    old,new = [([torch.full((2,),v) for _ in range(5)],torch.tensor(v)) for v in (0.,1.)]
    state,d = blend(old,new,[.75,.25,.5])
    assert d==.75 and [float(x[0]) for x in state]==[.25,.25,.25,.5,.5]
    print('Inputs, registration, block boundaries and bounded least squares passed.')


def inspect_trace(trace,adaptive):
    log = trace['log']
    assert len(log)==16 if not adaptive else 0<len(log)<=16
    best,stop,stale = 0,None,0
    saved = {0:DEFAULT}
    for i,row in enumerate(log,1):
        assert i*4==row['step']
        w = np.array(row['weights'])
        assert w.shape==(3,) and ((w>=0)&(w<=1)).all()
        if not adaptive:
            np.testing.assert_array_equal(w,1.)
        if best:
            assert row['improved']==(row['score'] < log[best//4-1]['score'])
        if row['improved']:
            best,stale = i*4,0
        else:
            stale += 1
            if adaptive:
                np.testing.assert_array_equal(row['physical'],saved[best])
        assert best==row['best_step']
        saved[4*i] = row['physical']
        if stale>=3 and stop is None:
            stop = best
            if adaptive:
                assert i==len(log)
    assert not adaptive or len(log)==16 or stop is not None
    return saved, best, best if stop is None else stop


def check(root,cuda,out):
    scores = load(out/'evaluation.json')
    assert set(scores)==set(CASES)
    run = solver()
    summary = {}
    for case,rows in scores.items():
        traces = load(out/f'{case}.json')
        assert traces['shift']==([4,0] if case=='registered' else [0,0])
        fixed,best,stop = inspect_trace(traces['joint'],False)
        changed,_,pick = inspect_trace(traces['adaptive'],True)
        checkpoint = torch.load(out/f'{case}.pt',weights_only=True,map_location='cpu')
        assert checkpoint['step']==pick and len(checkpoint['state'])==5
        assert all(t.shape[0]==215318 and t.isfinite().all() for t in checkpoint['state'])
        np.testing.assert_array_equal(checkpoint['parameters'],changed[pick])
        expected = dict(joint32=32,joint64=64,stop=stop,best64=best,adaptive=pick)
        assert set(expected)==set(rows)
        for name,s in rows.items():
            assert s['step']==expected[name]
            p = np.array(s['parameters'])
            np.testing.assert_array_equal(p,(changed if name=='adaptive' else fixed)[s['step']])
            for clip in ('velocity','reverse','impulse'):
                q,_ = run(p,load(root/f'test/{clip}.json'))
                ref = np.load(root/f'test/{clip}.npz')['poses'][0]
                cm = 100*np.sqrt(((q[:,:3]-ref[:,:3])**2).sum(1).mean())
                np.testing.assert_allclose(s[clip]['cm'],cm,atol=1.e-4,rtol=1.e-4)
            np.testing.assert_allclose(s['new_cm'],(s['velocity']['cm']+s['reverse']['cm'])/2)
        if case in ('clean','tint'):
            prior = load(cuda/case/'evaluation.json')
            for name in ('joint32','joint64'):
                old = np.mean([prior[name][k]['cm'] for k in ('velocity','reverse')])
                print(case,name,'delta from 6D (cm)',rows[name]['new_cm']-old)
        line = {k:round(rows[k]['new_cm'],5) for k in expected}
        summary[case] = dict(errors=line,steps=expected,
            renders={k:v['log'][-1]['renders'] for k,v in traces.items() if k!='shift'})
        print(case,line,expected,summary[case]['renders'])
    (out/'checked.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('room',type=Path)
    parser.add_argument('cuda',type=Path)
    parser.add_argument('out',nargs='?',type=Path)
    args = parser.parse_args()
    test_inputs(args.room,args.cuda)
    if args.out:
        check(args.room,args.cuda,args.out)
