"""One shared update function. Same weights applied to 3 or 5 rows.
No access to offline parameters, held trajectories or held errors.
"""
from pathlib import Path
import sys
import torch as t
import numpy as np
t.set_num_threads(1)


def read(out,name):
    with np.load(out/(name+'.npz')) as f:
        return {k:t.tensor(f[k],dtype=t.float32) for k in f.files}


def model(width):
    return t.nn.Sequential(t.nn.Linear(19,width),t.nn.ReLU(),t.nn.Linear(width,1))


def fit(x,y,width=24,state=None,epochs=36):
    t.manual_seed(27)
    x,y = x.reshape(-1,19),y.flatten()
    net = model(width)
    if state is None:
        mean,std = x.mean(0),x.std(0).clamp_min(.0001)
    else:
        mean,std,weights = state
        net.load_state_dict(weights)
    x = ((x-mean)/std).clamp(-5,5)
    w = t.log1p(1e6*abs(y))
    opt = t.optim.AdamW(net.parameters(),lr=.004 if state is None else .001)
    for _ in range(epochs):
        for i in t.randperm(len(x)).split(64):
            pred = net(x[i]).flatten()
            loss = t.nn.functional.binary_cross_entropy_with_logits(pred,(y[i]>0).float(),weight=w[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return mean,std,net.state_dict()


@t.no_grad()
def apply(state,x):
    mean,std,weights = state
    net = model(len(weights['0.bias']))
    net.load_state_dict(weights)
    return net(((x-mean)/std).clamp(-5,5)).squeeze(-1).sigmoid()


def models(out):
    F,R = [read(out,'global'+s) for s in 'FR']
    def both(f,r,n):
        return [t.cat([f[k][:n],r[k][:n]]) for k in ('x','gain')]
    shared = dict(forward=fit(F['x'],F['gain']),reverse=fit(R['x'],R['gain']),
                  mixed_equal=fit(*both(F,R,96)),mixed=fit(*both(F,R,192)),
                  wide=fit(*both(F,R,192),width=128))
    f,r = [read(out,'local'+s) for s in 'FR']
    x,y = both(f,r,128)
    local = [fit(x[i::16],y[i::16]) for i in range(16)]
    adapted = [fit(x[i::16],y[i::16],state=shared['mixed'],epochs=8) for i in range(16)]
    return shared,local,adapted


def decide(out,states,k):
    shared,local,adapted = states
    d = read(out,'test'+str(k))
    x = d['x']
    assert x.shape==(128,k,19)
    z = t.ones_like(x[...,0])
    rules = dict(keep=0*z,full=z,half=z*.5,quarter=z*.25,bg=z*t.tensor([1,0,1,0,0])[:k])
    for name,state in shared.items():
        rules[name] = apply(state,x)
    rules['binary'] = (rules['mixed']>.5).float()
    for name,models in [('local',local),('adapted',adapted)]:
        rules[name] = t.stack([apply(m,x[i::16]) for i,m in enumerate(models)],1).reshape(128,k)
    if k==5:
        rules['freeze_new'] = rules['mixed']*t.tensor([1,1,1,0,0])
    for name,val in rules.items():
        assert t.isfinite(val).all() and (val>=0).all() and (val<=1).all()
    np.savez(out/f'weights{k}.npz',**{n:w.numpy() for n,w in rules.items()})


if __name__=='__main__':
    out = Path(sys.argv[1])
    states = models(out)
    t.save(states,out/'models.pt')
    for k in (3,5):
        decide(out,states,k)
