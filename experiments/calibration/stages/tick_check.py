"""Check the position discontinuities without rendering or reference trajectories."""
import json
from pathlib import Path
import sys

import numpy as np

from contact_scan import native, native_model, POST, solver
from paired import rms
from routing import CASES, MODES


def compare(scan, act, hz):
    model = native_model(scan['mass'])
    paths, ticks = [], []
    for row in scan['rows']:
        q,hits = native(model, row['g'], act, hz)
        if hz == 960:
            assert [hits[0],hits[-1]] == [row['first'],row['last']]
        ticks.append(hits[0])
        paths.append(q[:,:3])
    delta = np.diff(np.stack(paths),axis=0)
    post = rms(delta[:,POST])
    pre = rms(delta[:,:14])
    cross = np.diff(ticks)!=0
    assert min(ticks) >= 13*(hz//30)
    return dict(hz=hz, n=int(cross.sum()), cross_cm=post[cross].mean(),
                within_cm=post[~cross].mean(), pre_cross_cm=pre[cross].mean(),
                pre_within_cm=pre[~cross].mean(), max_cm=post.max())


def slopes(scan, act, run):
    poses, jac = [], []
    for row in scan['rows']:
        q,j = run(np.array([scan['mass'],row['g']]), act)
        poses.append(q[:,:3])
        jac.append(j[:,:3,1])
    poses, jac = np.stack(poses), np.stack(jac)
    def alignment(offset, frames):
        secant = (poses[offset:,frames]-poses[:-offset,frames])/(.0005*offset)
        linear = jac[:-offset,frames]
        dot = (secant*linear).sum((1,2))
        crossed = np.diff([x['first'] for x in scan['rows']]) != 0
        change = np.convolve(crossed, np.ones(offset), mode='valid') > 0
        return dict(count=len(dot), opposed=int((dot<0).sum()), crosses=int(change.sum()),
                    opposed_cross=int(((dot<0)&change).sum()))
    return [dict(delta=.0005*i, pre=alignment(i,slice(0,14)), post=alignment(i,POST))
            for i in (1,10,40,100)]


def actual_steps(out, act, run):
    logs = {}
    for case in CASES:
        for mode in MODES:
            name = f'{case}_{mode}'
            rows = json.loads((out/f'{name}.json').read_text())
            params = np.array([rows[0]['before']]+[s['after'] for s in rows])
            steps = [run(p,act) for p in params]
            ticks = []
            for p,(q,_) in zip(params,steps):
                poses,hits = native(native_model(p[0]), p[1], act)
                np.testing.assert_allclose(poses,q,atol=1e-7,rtol=0)
                ticks.append(hits[0])
            linear = np.einsum('tfjk,tk->tfj', np.stack([x[1][:,:3] for x in steps[:-1]]),
                               np.diff(params,axis=0))
            observed = np.diff(np.stack([x[0][:,:3] for x in steps]),axis=0)
            def negative(frames):
                dot = (linear[:,frames]*observed[:,frames]).sum((1,2))
                return np.flatnonzero(dot<0).tolist()
            logs[name] = dict(first=ticks, training_opposed=negative(slice(0,14)),
                              frame13_opposed=negative([13]), later_opposed=negative(POST))
    return logs


def main(room,out):
    scan = json.loads((out/'contact.json').read_text())
    act = json.loads((room/'control/action.json').read_text())
    results = [compare(scan,act,hz) for hz in (960,1920,3840,7680)]
    for row in results:
        print(row)
    run = solver()
    directions = slopes(scan,act,run)
    print(directions)
    logs = actual_steps(out,act,run)
    (out/'ticks.json').write_text(json.dumps(dict(rates=results,directions=directions,actual=logs),
                                             allow_nan=False,indent=2))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
