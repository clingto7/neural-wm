"""Use identical, already fixed 6G updates to test the two local pose predictions."""
import json
from pathlib import Path
import sys

import numpy as np

from routing import CASES, MODES
from impact import impact_solver
from contact_scan import POST


def measure(q,linear,indices,changed):
    real = np.diff(q,axis=0)[:,indices]
    guess = linear[:,indices]
    negative = (guess*real).sum((1,2))<0
    dist = np.linalg.norm(guess-real,axis=2)
    return dict(opposed=int(negative.sum()),same_opposed=int(negative[~changed].sum()),
                error_cm=float(100*np.sqrt((dist**2).mean(axis=1)).mean()))


def main(room,old,out):
    run = impact_solver()
    action = json.loads((room/'control/action.json').read_text())
    reference = json.loads((old/'ticks.json').read_text())['actual']
    results = {}
    for case in CASES:
        for mode in MODES:
            name = case+'_'+mode
            rows = json.loads((old/f'{name}.json').read_text())
            params = np.array([rows[0]['before']]+[r['after'] for r in rows])
            data = [run(p,action) for p in params]
            q,raw,aligned,ticks = [np.stack(m) for m in zip(*data)]
            np.testing.assert_array_equal(ticks,reference[name]['first'])
            changed = np.diff(ticks)!=0
            log = results[name] = dict(changed=int(changed.sum()))
            for key,j in [('raw',raw),('aligned',aligned)]:
                pred = np.einsum('tfjk,tk->tfj',j[:-1,:,:3],np.diff(params,axis=0))
                log[key] = {k: measure(q[:,:,:3],pred,frames,changed)
                            for k,frames in [('early',slice(0,14)),('later',POST)]}
            assert log['raw']['later']['opposed']==len(reference[name]['later_opposed'])
        print(case,'checked',flush=True)
    (out/'diagnostic.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    for k in ('early','later'):
        for method in ('raw','aligned'):
            v = [x[method][k] for x in results.values()]
            print(k,method,sum(x['opposed'] for x in v),sum(x['same_opposed'] for x in v),
                  np.mean([x['error_cm'] for x in v]))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
