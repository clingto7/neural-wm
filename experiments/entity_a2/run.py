"""A2 v1. From experiments/entity_a2 on Mac, Python 3.11 torch 2.6.0 CPU.
py=$HOME/Documents/tmp/wm4c/mj/bin/python
out=$HOME/Documents/tmp/neural-wm-a2-v1
"$py" -B run.py "$out" --test
"$py" -B run.py "$out" --test --mj

Calibration and scores use frames 0..15 at 25 Hz. World points (m), signed
impulses (N s). All runs reset motion. Parameters persist for incremental.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import oracle
from model import DEFAULT, MARGIN, initialize,solve,fit,choose

ACTIONS = [(-.075,.125),(-.075,-.087),(.075,.078)]
DEV = [(.07,-.09),(-.07,-.061),(.07,.098)]
TEST = [(.071,-.145),(-.069,-.066),(.068,.095),(.009,-.071),(-.012,.076)]


def calibrate(splats,video):
    e = initialize(splats)
    v = torch.as_tensor(video)
    default = torch.tensor(DEFAULT,dtype=torch.float64).repeat(len(v),1)
    results = {'initial':(default,torch.zeros(len(v),dtype=torch.bool),torch.zeros(len(v)))}
    def pair(indices,mode='joint',starts=(None,None)):
        args = e,[ACTIONS[i] for i in indices],v[:,indices]
        return tuple(fit(*args,split,mode,start) for split,start in zip((False,True),starts))
    first = pair([0])
    results['A'] = choose(*first)
    second = pair([0,1])
    results['AB'] = choose(*second)
    both = pair([0,1,2])
    results['joint'] = choose(*both)
    results['properties'] = (both[0][0],results['initial'][1],results['initial'][2])
    # Stop only the cut -> mass -> motion gradient, retaining its visual path.
    results['stop_mass_grad'] = choose(both[0],fit(e,ACTIONS,v,True,'visual'))
    results['latest'] = choose(*pair([2]))
    results['structure'] = choose((default,
        fit(e,ACTIONS,v,False,'structure',steps=0)[1]),fit(e,ACTIONS,v,True,'structure'))
    # Only parameters and accumulated model evidence persist. No replay.
    old = first
    for i in [1,2]:
        new = pair([i],starts=tuple(s[0] for s in old))
        old = tuple((n[0],n[1]+o[1]) for n,o in zip(new,old))
    results['incremental'] = choose(*old)
    return e,results


def score(private,e,results,actions,engine,out):
    truth,two = private
    ref = np.array([[oracle.trajectory(p,b,a,engine) for a in actions]
                    for p,b in zip(truth,two)])
    data = {}
    for key,(params,split,gap) in results.items():
        d = torch.where(split[:,None,None,None],solve(params,e,actions,True),
                        solve(params,e,actions,False)).numpy()
        err = d-ref
        cm = np.sqrt((err**2).mean((2,3)))*100
        speed = np.sqrt((np.diff(err,axis=2)**2).mean((2,3)))/.04
        c = params[:,2].numpy()
        penetration = np.maximum(0,d[...,0]-d[...,1]).max((1,2))*1000
        data[key] = dict(params=params.tolist(),split=split.tolist(),gap=gap.tolist(),
                         cm=cm.tolist(),speed=speed.tolist(),overlap_mm=penetration.tolist())
        print(key,'one/two cm',np.round([cm[~two].mean(),cm[two].mean()],4),
              'separate/unknown',split.sum().item(),(gap.abs()<=MARGIN).sum().item(),
              'cut mm',round(abs(c[two]-truth[two,2]).mean()*1000,3),
              'm,mu MAE',np.round(abs(params.numpy()-truth).mean(0)[:2],4),flush=True)
    data['private'] = dict(params=truth.tolist(),split=two.tolist(),actions=actions)
    (out/'results.json').write_text(json.dumps(data,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--mj',action='store_true')
    parser.add_argument('--test',action='store_true')
    args = parser.parse_args()
    engine = 'mj' if args.mj else 'rail'
    out = args.out/(('test-' if args.test else 'dev-')+engine)
    out.mkdir(exist_ok=True,parents=True)
    private = oracle.worlds(2501,32) if args.test else oracle.worlds(31,4)
    g,v = oracle.observe(private,ACTIONS,engine)
    start = time.perf_counter()
    e,results = calibrate(g,v)
    print('Calibration seconds',time.perf_counter()-start)
    score(private,e,results,TEST if args.test else DEV,engine,out)
    np.savez(out/'observed.npz',g=g,video=v)
