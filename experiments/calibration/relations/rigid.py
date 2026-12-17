"""Apply the same RGB-only rigid fit to each frozen partition."""
from pathlib import Path
import sys
import numpy as np
import torch
from evidence import SCENES, folder, scene
from group import MODES, assign
from motion import FRAMES


def transform(x,centers,index,params,t):
    v,omega = params.split(3,dim=1)
    a = omega*t
    theta = a.norm(dim=1,keepdim=True)
    s = torch.sinc(theta/torch.pi)
    c = .5*torch.sinc(theta/(2*torch.pi)).square()
    offset = x-centers[index]
    first = torch.linalg.cross(a[index],offset)
    return t*v[index]+s[index]*first+c[index]*torch.linalg.cross(a[index],first)


def fit_rigid(s,groups):
    # All groups start with zero linear and angular velocity even at transfer.
    m = int(groups.max())
    ids = torch.from_numpy(np.flatnonzero(groups))
    index = torch.from_numpy(groups[groups>0].astype('i8')-1)
    x = s.x[ids]
    centers = torch.zeros(m,3).index_add(0,index,x)/torch.bincount(index)[:,None]
    v = torch.zeros(m,3,requires_grad=True)
    omega = torch.zeros(m,3,requires_grad=True)
    optimizer = torch.optim.Adam([dict(params=[v],lr=.045),dict(params=[omega],lr=.08)],
                                 betas=(.85,.99),eps=.003)
    history = []

    def step(frame):
        dx = torch.zeros_like(s.x)
        dx[ids] = transform(x,centers,index,torch.cat([v,omega],1),s.t[frame])
        return dx

    for j in range(100 if m else 0):
        k = FRAMES[j % min(2+j//12,len(FRAMES))]
        optimizer.zero_grad()
        d = step(k)
        residual = s.residual(s.x+d,k)
        loss = residual.square().sum()+.03*d.square().sum()+.005*omega.square().sum()
        loss.backward()
        history.append([k,loss.item()])
        for group,lr in zip(optimizer.param_groups,(.045,.08)):
            group['lr'] = lr*(1 if j<60 else .3 if j<85 else .08)
        optimizer.step()
    with torch.no_grad():
        frames = FRAMES+[18,24]
        dx = torch.stack([step(k) for k in frames])
        assert torch.isfinite(dx).all()
        return dict(keep=s.keep,groups=groups,params=torch.cat((v,omega),1).numpy(),
                    centers=centers.numpy(),history=np.asarray(history),frames=frames,
                    dx=dx.numpy())


def run(base,root):
    output = root/'rigid'
    output.mkdir()
    for name in (*SCENES,'transfer'):
        src = folder(base,root,name)
        s = scene(src)
        (output/name).mkdir()
        if name=='transfer':
            assert (src/'multi.npz').read_bytes()==(root/'cases/split/multi.npz').read_bytes()
        else:
            with np.load(root/f'evidence/{name}.npz') as f:
                np.testing.assert_array_equal(f['keep'],s.keep)
                v = f['velocity']
        for mode in MODES:
            if name=='transfer':
                with np.load(output/f'split/{mode}.npz') as f:
                    ids = f['groups']
            else:
                ids = assign(s.x.numpy(),v,mode)
            result = fit_rigid(s,ids)
            np.savez_compressed(output/name/f'{mode}.npz',**result)
            print(name,mode,np.bincount(ids),np.round(result['params'][:,:3],2).tolist(),flush=True)


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
