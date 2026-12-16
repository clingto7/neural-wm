"""M5 v1. One 5C ball ID 3, 960 Hz, 31 frames 0..30 @30 Hz.
COM along +x. Actions (gap m, speed m/s, impulse N s). No mass hint.
"""
import sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'m4'))
from bank import N,anchors,pair,scale,lo,hi,features,jax,j,observe,render,cost
from scene import sim
from policy import fit,apply

ACTIONS = [(0.39,.42,0.),(0.,.61,0.),(.34,0.,.075)]
HELD = [(.18,.70,0.),(0.,.48,0.),(.24,0.,.060)]


def simulate(p,a):
    # Derivative includes d(J/m)/dm. Reset state, keep world parameters.
    return sim(p,a[0],a[1]+a[2]/p[4])


def auxiliary(p,a):
    q = simulate(p,a)
    return q,q


roll = jax.jit(jax.vmap(simulate,(0,None)))
jac = jax.jit(jax.vmap(jax.jacfwd(auxiliary,has_aux=True),(0,None)))


def generate(seed):
    anchor = anchors(seed,N)
    p,target,(_,_,angle,color,est,_) = pair(anchor,seed+10000,5)
    clips = []
    for i,action in enumerate(ACTIONS):
        noise = pair(anchor,seed+20000+i*1000,5)[2][-1]
        q = roll(target,j.array(action))
        clips.append((j.array(action),observe(q,angle,color,noise)))
    return p,target,angle,color,est,clips


def proposal(p,angle,est,clip):
    a,video = clip
    dq,q = jac(p,a)
    step,x,diag = features(q,dq,angle,est,video,j.ones(5))
    return j.clip(p+scale*step,lo,hi),x,diag


def training(out):
    examples = []
    for seed in range(5100,5108):
        prior,target,angle,color,est,clips = generate(seed)
        for clip in clips:
            a = clip[0]
            cand,x,diag = proposal(prior,angle,est,clip)
            clean = render(roll(target,a),angle,color)
            def loss(p):
                return cost(roll(p,a),angle,est,clean)
            full = loss(cand)
            gain = j.stack([loss(cand.at[:,i].set(prior[:,i]))-full for i in range(5)],1)
            examples.append((np.asarray(x),np.asarray(gain),np.asarray(diag)))
        print('training',seed,flush=True)
    x,y,s = [np.stack(v) for v in zip(*examples)]
    assert np.isfinite(x).all() and np.isfinite(y).all()
    np.savez(out/'training.npz',x=x,y=y,sens=s)
    state = fit(torch.Tensor(x),torch.Tensor(y))
    torch.save(state,out/'m5.pt')
    print('median sensitivities',np.median(s.reshape(-1,3,N,5),axis=(0,2)))


if __name__=='__main__':
    training(Path(sys.argv[1]))
