"""6I. Motion evidence and group proposals from anonymous, optimized 3DGS."""
from pathlib import Path
from hashlib import sha256
import sys
import shutil
import numpy as np
import torch

import gs
sys.path[:0] = [str(gs.CAL/'relations'),str(gs.CAL/'one_ball')]
from group import assign, graph
from seed import seed

FRAMES = [1,2,4,8,12]
PARTITIONS = dict(geometry=.55, links=.55, relative=.8)


def reconstruct(folder, dest, existing):
    if not (dest/'reconstruction.pt').exists():
        dest.mkdir(exist_ok=True)
        if existing:
            shutil.copyfile(existing/'reconstruction.pt',dest/'reconstruction.pt')
        else:
            paths = [folder/f'{i}.npz' for i in range(3)]
            initial = seed(paths)
            order = np.random.default_rng(128).permutation(len(initial['xyz_m']))
            for path in paths:
                shutil.copyfile(path,dest/path.name)
            np.savez_compressed(dest/'seed.npz',**{k:v[order] for k,v in initial.items()})
            gs.reconstruct(dest,dest)
    path = dest/'reconstruction.pt'
    data = torch.load(path,weights_only=True,map_location='cuda')
    assert len(data['log'])==600
    print(folder.name,len(data['state'][0]),sha256(path.read_bytes()).hexdigest(),flush=True)
    return data['state']


def nodes(x, pitch=.05):
    # All splats remain in the renderer. Only the motion degrees of freedom are pooled.
    _, ids = np.unique(np.floor(x/pitch),axis=0,return_inverse=True)
    ids = ids.ravel()
    centers = np.stack([np.bincount(ids,w) for w in x.T],axis=1)/np.bincount(ids)[:,None]
    return centers,ids


def evidence(state,clip,t,centers,ids,fill):
    from gsplat import rasterization
    video,(view,k) = clip
    n,h,w,_ = video.shape
    x,q,s,o,c = gs.fields(state)
    index = torch.as_tensor(ids,dtype=torch.long,device=x.device)
    kernel = graph(centers)
    neighbors = torch.as_tensor(kernel.indices.reshape(-1,13),device=x.device,dtype=torch.long)
    weights = x.new_tensor(kernel.data.reshape(-1,13,1))

    def smooth(a):
        return (a[neighbors]*weights).sum(1)

    backdrop = video[:max(FRAMES)+1].quantile(.5,dim=0) if fill else 0.
    def render(y):
        image,alpha,_ = rasterization(y,q,s,o,c,view,k,w,h,near_plane=.04,packed=False)
        return image[0]+(1-alpha[0])*backdrop

    zero = render(x)
    speed = x.new_zeros((len(centers),3),requires_grad=True)
    opt = torch.optim.Adam([speed],lr=.045,eps=.003,betas=(.85,.99))
    log = []
    for step in range(120):
        frame = FRAMES[step%min(len(FRAMES),2+step//15)]
        dt = float(t[frame]-t[0])
        opt.zero_grad(set_to_none=True)
        dx = dt*speed
        diff = (render(x+dx[index])-zero)-(video[frame]-video[0])
        # Average over 2x2 pixels to suppress rasterizer noise at motion boundaries.
        pooled = diff.reshape(h//2,2,w//2,2,3).mean((1,3))
        loss = pooled.square().sum()+.5*dx.square().sum()
        loss.backward()
        with torch.no_grad():
            for _ in range(6):
                speed.grad.copy_(smooth(speed.grad))
            opt.step()
            speed.copy_(smooth(speed))
        log.append(loss.detach())
    if not torch.isfinite(speed).all():
        raise FloatingPointError('velocity')
    return speed.detach().cpu().numpy(), torch.stack(log).cpu().numpy()


def run(obs,root,base,*names):
    root.mkdir(exist_ok=True)
    for folder in sorted(obs.iterdir(),key=lambda d:(d.name!='impulse',d.name)):
        if not folder.is_dir() or (names and folder.name not in names):
            continue
        dest = root/folder.name
        state = reconstruct(folder,dest,base if folder.name=='impulse' else None)
        centers,ids = nodes(state[0].cpu().numpy())
        for path in sorted(folder.glob('clip-*.npz')):
            clip = gs.camera(path,'cuda')
            with np.load(path) as a:
                t = a['t']
            for fill in (False,True):
                out = dest/(path.stem+('-fill.npz' if fill else '-raw.npz'))
                if out.exists():
                    continue
                velocity,log = evidence(state,clip,t,centers,ids,fill)
                groups = {k:assign(centers,velocity,k,tau)[ids] for k,tau in PARTITIONS.items()}
                np.savez_compressed(out,centers=centers,ids=ids,velocity=velocity,loss=log,**groups)
                print(out.name,{k:np.bincount(v)[1:].tolist() for k,v in groups.items()},flush=True)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),*sys.argv[4:])
