"""A4 contact v1. Synthetic three-dimensional ballistic probe, four unknown
contact effects plus plane offset. World units m, s. No state labels in fit.
python -B bounce.py OUTPUT [--test]. Release at frame 0, cameras at 50 Hz.
Fit frames 7..18, evaluate frames 1..25. The initial visible tabletop stays
flat at z=0. Only the ball layer moves. Orthographic cameras along x and y.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch

R=.025
DEFAULT=[0.,0.,0.,.65,.84]
# initial xyz, known world velocity m/s
TRAIN=[[-.125,-.075,.23,.22,.02,0],[.12,-.055,.199,-.05,.20,0],
       [.01,.11,.25,-.16,-.02,0]]
TEST=[[-.05,.06,.27,.25,-.17,0],[.09,.075,.22,-.28,-.05,-.13],
      [-.075,-.11,.185,.20,.27,.1]]
DEV=[[.04,.02,.22,.21,.03,0]]
FRAMES=np.arange(7,19)
GRID=(np.arange(24)-11.5)*.021
WIDTH=.017
COLOR=np.array([.88,.45,.16])
SCALE=[.016,.055,.055,.12,.1]

def tensor(a):
    return torch.as_tensor(a,dtype=torch.float64)

def dynamics(params,commands,frames,radius=R):
    # z = h + ax + by. The impulse alters normal and tangential velocity.
    h,a,b,e,s=params.unbind(1)
    n=torch.stack((-a,-b,torch.ones_like(h)),1)
    n=n/n.norm(dim=1,keepdim=True)
    offset=h*n[:,2]+radius
    n=n[:,None,:]
    p,v=tensor(commands).split(3,dim=1)
    p,v=p[None],v[None]
    gravity=tensor([0,0,-9.81])
    acc=-gravity@n.squeeze(1).T
    time=tensor(frames)[None,None,:,None]/50
    result=p[:,:,None]+v[:,:,None]*time+.5*gravity*time.square()
    elapsed=0.
    impacts=[]
    for i in range(3):
        vn=(v*n).sum(-1)
        gap=(p*n).sum(-1)-offset[:,None]
        dt=(vn+torch.sqrt((vn.square()+2*acc[:,None]*gap).clamp_min(1.e-10)))/acc[:,None]
        elapsed=elapsed+dt
        impacts.append(elapsed)
        t=dt[:,:,None]
        p=p+v*t+gravity*t.square()*.5
        v=v+gravity*t
        normal=(v*n).sum(-1,keepdim=True)*n
        v=s[:,None,None]*(v-normal)-e[:,None,None]*normal
        rem=time-elapsed[:,:,None,None]
        result=torch.where(rem>=0,p[:,:,None]+v[:,:,None]*rem+.5*gravity*rem.square(),result)
    return result,torch.stack(impacts,-1)

def image(p):
    # Separable Gaussian appearance. Static background cancels in RGB loss.
    x,y,z=p.unbind(-1)
    uv=torch.stack((x,y),-1)
    u=torch.exp(-.5*((uv[...,None]-tensor(GRID))/WIDTH).square())
    v=torch.exp(-.5*((z[...,None]-.16-tensor(GRID))/WIDTH).square())
    return u[...,None,:]*v[...,None,:,None]

def reference(params,commands,frames):
    # Independent 10 kHz stepper projecting out residual penetration on impact.
    h,a,b,e,s=params.T
    normal=np.stack([-a,-b,np.ones_like(h)],1)
    normal/=np.linalg.norm(normal,axis=1,keepdims=True)
    z0=h*normal[:,2]+R
    normal=normal[:,None,:]
    p,v=[np.broadcast_to(c,(len(h),len(commands),3)).copy() for c in np.split(np.asarray(commands),2,axis=1)]
    points=[]
    for i in range(1,200*max(frames)+1):
        p+=v*.0001
        p[:,:,2]-=4.905e-8
        v[:,:,2]-=.000981
        gap=(p*normal).sum(-1)-z0[:,None]
        if (gap<0).any():
            p-=normal*gap.clip(max=0)[:,:,None]
            vn=(v*normal).sum(-1,keepdims=True)*normal
            v=np.where((gap<0)[:,:,None],s[:,None,None]*(v-vn)-e[:,None,None]*vn,v)
        if i%200==0 and i//200 in frames:
            points.append(p.copy())
    return np.stack(points,2)

def observe(truth,commands,seed):
    pos=reference(truth,commands,FRAMES)
    dx=pos[...,:2,None]-GRID
    dz=pos[...,2,None]-.16-GRID
    layer=np.exp(-.5*(dx[...,None,:]**2+dz[...,None,:,None]**2)/WIDTH**2)
    rgb=layer[...,None]*COLOR
    rgb+=np.random.default_rng(seed).normal(0,.004,rgb.shape)
    return tensor(np.round(rgb.clip(0,1)*255)/255)

def fit(rgb,acts,mode,steps=95):
    # Project onto the fixed color direction. The discarded orthogonal residual
    # is constant in all learned parameters, so the RGB optimum is unchanged.
    target=(rgb@tensor(COLOR))/float(COLOR@COLOR)
    mask=tensor(dict(joint=[1]*5,plane=[1,1,1,0,0],response=[0,0,0,1,1])[mode])
    x=torch.zeros((len(rgb),5),dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam([x],lr=.085)
    for i in range(steps+1):
        params=tensor(DEFAULT)+x*tensor(SCALE)*mask
        pred=image(dynamics(params,acts,FRAMES)[0])
        residual=pred-target
        # Coarse projection terms aid registration at large displacements.
        loss=residual.square().mean()+.06*(residual.sum(-1).square().mean()+residual.sum(-2).square().mean())
        if i==steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(-2,2)
            x[:,4].clamp_(max=1.6)
            if i==65:
                opt.param_groups[0]['lr']=.025
    return params.detach()

def main(out,test):
    torch.set_num_threads(2)
    seed,n=(5142,24) if test else (37,4)
    truth=np.random.default_rng(seed).uniform([-.016,-.075,-.075,.55,.72],[.016,.075,.075,.81,.97],(n,5))
    rgb=observe(truth,TRAIN,seed+100)
    models=dict(initial=tensor(np.tile(DEFAULT,(n,1))),one=fit(rgb[:,:1],TRAIN[:1],'joint'))
    for mode in ['response','plane','joint']:
        models[mode]=fit(rgb,TRAIN,mode)
    actions=TEST if test else DEV
    frames=np.arange(1,26)
    ref=reference(truth,actions,frames)
    scores=dict(truth=truth.tolist())
    examples=dict(ref=ref,video=rgb.numpy(),truth=truth)
    for key,p in models.items():
        path,times=dynamics(p,actions,frames)
        xyz=path.numpy()
        error=xyz-ref
        cm=100*np.sqrt((error**2).sum(-1).mean(2))
        speed=np.sqrt((np.diff(error,axis=2)**2).sum(-1).mean(2))*50
        scores[key]=dict(params=p.tolist(),cm=cm.tolist(),speed=speed.tolist())
        examples[key]=xyz
        print(key,round(cm.mean(),4),np.abs(p.numpy()-truth).mean(0).round(5),flush=True)
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'contact.npz',**examples)
    (out/'contact.json').write_text(json.dumps(scores,allow_nan=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--test',action='store_true')
    args=parser.parse_args()
    main(args.out/('test' if args.test else 'dev'),args.test)
