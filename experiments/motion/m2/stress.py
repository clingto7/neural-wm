"""Fresh worlds only. Compare a cheap magnitude rule to the frozen selector."""
from pathlib import Path
import sys
import torch as t
from worlds import generate,proposals,render
from learn import labels
from evaluate import decisions,score


def threshold():
    # Calibrate once on the same training worlds; clean RGB replay, no true mu.
    rows = []
    for seed in range(100,124):
        inputs,(world,*_) = generate(64,seed)
        prior,start,v,obs = inputs
        p,_ = proposals(*inputs)
        _,cost = labels(p,start,v,render(world,start,v))
        rows.append(((p[:,3,:,0]-prior[:,:,0]).abs(),cost[:,:,0,0],cost[:,:,0,3]))
    step,keep,update = [t.cat(b) for b in zip(*rows)]
    grid = t.arange(31)*.001
    risk = t.where(step[...,None]>grid,update[...,None],keep[...,None]).mean((0,1))
    return grid[risk.argmin()]


def run(out,cut,seed,small,moving):
    inputs,meta = generate(256,seed,moving,small)
    prior,start,v,_ = inputs
    pred,idx = decisions(out,inputs)
    robust = pred['robust']
    def gate(accept):
        p = robust.clone()
        p[:,:,0] = t.where(accept,p[:,:,0],prior[:,:,0])
        return p
    pred['threshold'] = gate((robust[:,:,0]-prior[:,:,0]).abs()>cut)
    pred['learn_gate'] = gate(idx[:,:,0]!=0)
    true = meta[0]
    print('seed',seed,'small',small,'moving',moving)
    results = {}
    for name in ['keep','robust','threshold','learn_gate','vote1536']:
        err,z = score(pred[name],prior,true,start)
        results[name] = err
        print(name,*[round(float(a),4) for a in z[:4]])
    return results


if __name__=='__main__':
    out = Path(sys.argv[1])
    cut = threshold()
    print('mu threshold',float(cut),'mean_cm p90_cm damage_pct missed_pct')
    data = {}
    for k in range(4):
        data[k] = run(out,cut,400+k,bool(k%2),bool(k//2))
    t.save(data,out/'stress.pt')
