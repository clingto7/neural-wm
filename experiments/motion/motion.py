"""M1 v1. Run from repository root with wm4c/mj/bin/python -B."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'calibration'))
sys.path.insert(0, str(Path.home() / 'ws/interactive-gs'))
from spin_probe import dynamics, jax, jnp as j, SHOTS
from room_cases import TARGET, W, H, N
from scene import camera

ROOT = Path.home() / 'Documents/tmp/wm4c/spin'
Y, X = j.mgrid[2:H:4, 2:W:4]
MODES = ['rgb', 'joint', 'split', 'radius']
# rgb updates all using MSE. joint adds motion everywhere. split sends motion
# only to physics. radius also sends motion (instead of RGB) to visual size.


def features(video):
    # Temporal contrast removes static background. Preserve all spatial peaks.
    delta = video - video.mean(0)
    energy = j.sqrt((delta**2).sum(-1) + 1e-8) - 1e-4
    def blur(n, sigma):
        u = j.arange(n)
        k = j.exp(-0.5*((u[:, None]-u)/sigma)**2)
        return k/k.sum(1, keepdims=True)
    def level(s):
        a = blur(H//4, s) @ energy @ blur(W//4, s).T
        return a/j.sqrt((a*a).sum((1,2),keepdims=True)+1e-7)
    return j.stack([level(s) for s in (1.5, 6.)])


def objective(pred, ref, target):
    rgb = 1000*j.mean((pred-ref)**2)
    motion = ((features(pred)-target)**2).sum((-1,-2)).mean()
    return j.stack([rgb,motion])


def route(grads, mode, nphys, nradii=1):
    rgb,motion = grads
    if mode == 'rgb':
        return rgb
    if mode == 'joint':
        return rgb+motion
    boundary = nphys + nradii*(mode == 'radius')
    return np.r_[motion[:boundary],rgb[boundary:]]


def adam(p,g,m,v,i,lr,lo,hi):
    m = .8*m+.2*g
    v = .95*v+.05*g*g
    step = (m/(1-.8**i))/(np.sqrt(v/(1-.95**i))+1e-10)
    return np.clip(p-lr*step,lo,hi),m,v


def disc(x,y,r):
    return jax.nn.sigmoid((r[:,None,None]-j.sqrt(
        (X-x[:,None,None])**2+(Y-y[:,None,None])**2+1e-6))/1.25)[...,None]


def ball(q,visual,bg):
    V,K = camera(SHOTS['train'][2],TARGET,W,H)
    uvz = (q[:,:3] @ V[:3,:3].T+V[:3,3]) @ K.T
    x,y,z = uvz.T
    alpha = disc(x/z,y/z,visual[0]*K[0,0]/z)
    return bg+alpha*(visual[1:]-bg)


def train_input():
    path = ROOT/'train.mp4'
    print('sha256', hashlib.sha256(path.read_bytes()).hexdigest())
    raw = subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(path),
                                   '-pix_fmt','rgb24','-f','rawvideo','-'])
    return np.frombuffer(raw,np.uint8).reshape(N,H,W,3)/255.


def observe(raw,case):
    if case == 'dim':
        raw = .7*raw
    elif case == 'shift':
        raw = np.pad(raw,((0,0),(0,0),(4,0),(0,0)),mode='edge')[:,:,:W]
    elif case == 'block':
        raw = raw.copy()
        raw[:,60:150,250:290] = .4
    elif case != 'clean':
        raise ValueError(case)
    return raw.reshape(N,H//4,4,W//4,4,3).mean((2,4))


def loss(q,visual,bg,ref,target):
    return objective(ball(q[:len(ref)],visual,bg),ref,target)


grad_fn = jax.jit(jax.jacrev(loss,argnums=(0,1)))
values = jax.jit(loss)


def inputs(raw,case):
    ref = observe(raw,case)
    return np.median(ref,axis=0),ref,features(j.asarray(ref))


def evaluate_fit(diff,p,obs):
    jac,q = diff(j.asarray(p[:2]),*SHOTS['train'][:2])
    dq,dv = grad_fn(q,p[2:],*obs)
    return np.c_[np.einsum('tij,kti->kj',jac,dq),dv],q


def fit(diff,obs,mode,prefix):
    p = np.array([110.,.006,.070,.65,.42,.29])
    lo = [5,.001,.04,0,0,0]
    hi = [180,.3,.13,1,1,1]
    for n,steps,rate in [(15,22,8.),(23,12,2.),(31,12,.6)]:
        bg,ref,target = obs
        stage = (bg,ref[:n],features(j.asarray(ref[:n]))) if prefix else obs
        m = v = 0.
        for i in range(1,steps+1):
            grads,_ = evaluate_fit(diff,p,stage)
            g = route(grads,mode,2)
            p,m,v = adam(p,g,m,v,i,rate*np.array([1.,.00024,.0004,.007,.007,.007]),lo,hi)
            assert np.isfinite(p).all()
    return p


def check(sim,diff,obs):
    for b,mu in [(110.,.006),(35.,.019)]:
        p = np.array([b,mu,.070,.65,.42,.29])
        grads,_ = evaluate_fit(diff,p,obs)
        def f(v):
            return np.asarray(values(sim(j.asarray(v[:2]),*SHOTS['train'][:2]),v[2:],*obs))
        for scale in [1.,.1]:
            h = scale*np.array([.001,1e-7,1e-6,1e-5,1e-5,1e-5])
            fd = np.stack([(f(p+d)-f(p-d))/(2*s) for d,s in zip(np.diag(h),h)],1)
            print('grad',b,scale,grads[:,:2],fd[:,:2],
                  'max_scaled_err',np.max(abs(grads-fd)/(1+abs(fd))))


def main():
    sim,diff = dynamics()
    raw = train_input()
    prefix = '--prefix' in sys.argv
    print('prefix',prefix)
    bg,ref,target = inputs(raw,'clean')
    check(sim,diff,(bg,ref[:15],features(j.asarray(ref[:15]))) if prefix else (bg,ref,target))
    for case in ['clean','dim','shift','block']:
        obs = inputs(raw,case)
        for mode in MODES:
            p = fit(diff,obs,mode,prefix)
            q = sim(j.asarray(p[:2]),*SHOTS['train'][:2])
            print(json.dumps([case,mode,p.tolist(),values(q,p[2:],*obs).tolist()]),flush=True)


if __name__ == '__main__':
    main()
