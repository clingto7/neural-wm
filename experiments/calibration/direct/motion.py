"""6B. No labels, trajectories, motion detector, or action at optimization time."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
import torch
from render import Scene

FRAMES = [1,2,4,8,12]
MODES = ('velocity','free','smooth','slots','strong','sparse')


def graph(x):
    d,j = cKDTree(x).query(x,k=13)
    # Spatial regularizer only. No component extraction or motion votes.
    w = np.exp(-.5*(d/.06)**2)*(d<.105)
    w /= w.sum(1,keepdims=True)
    return csr_matrix((w.ravel(),j.ravel(),np.arange(0,w.size+1,13)),shape=(len(x),len(x)))


def smooth(t, kernel, count):
    a = t.detach().numpy()
    for _ in range(count):
        a = kernel @ a
    t.copy_(torch.from_numpy(a))


def fit(scene, mode, kernel, frames=FRAMES):
    assert mode in MODES
    n = len(scene.x)
    times = scene.t[frames,None,None]
    free = mode=='free'
    slots = mode=='slots'
    if free:
        param = torch.zeros(len(frames),n,3,requires_grad=True)
    elif slots:
        param = torch.full((n,2),-3.,requires_grad=True)
        # Nonidentical initial translations allow gradients of the assignments.
        speed = torch.tensor([[.15,.08,.05],[-.15,-.08,-.05]],requires_grad=True)
    else:
        param = torch.zeros_like(scene.x,requires_grad=True)
    groups = [dict(params=[param],lr=.22 if slots else .045,eps=.003)]
    if slots:
        groups.append(dict(params=[speed],lr=.04,eps=.003))
    opt = torch.optim.Adam(groups,betas=(.85,.99))
    def displacement(k):
        if slots:
            w = torch.cat((torch.zeros(n,1),param),dim=1).softmax(1)
            return times[k]*(w[:,1:2]*speed[0]+w[:,2:3]*speed[1])
        return times[k]*(param[k] if free else param)

    history = []
    for step in range(120):
        # Same forward/backward budget, increasing time horizon.
        k = step % min(len(frames),2+step//15)
        opt.zero_grad()
        dx = displacement(k)
        residual = scene.residual(scene.x+dx,frames[k])
        loss = residual.square().sum()+.5*dx.square().sum()
        loss.backward()
        history.append([frames[k],loss.item(),param.grad.norm().item()])
        if mode in ('smooth','slots','strong','sparse'):
            smooth(param.grad,kernel,20 if mode=='strong' else 6)
        opt.step()
        if mode in ('smooth','slots','strong','sparse'):
            with torch.no_grad():
                smooth(param,kernel,4 if mode=='strong' else 1)
                if mode=='sparse':
                    # Proximal group shrinkage, same strength for every 3D vector.
                    norms = param.norm(dim=1,keepdim=True).clamp_min(1e-12)
                    param.mul_((1-.008/norms).clamp_min(0))

    with torch.no_grad():
        dx = torch.stack([displacement(k) for k in range(len(frames))])
        images = torch.stack([scene.render(scene.x+d) for d in dx])
        errors = ((images-scene.zero)-(scene.ref[frames]-scene.ref[0])).square().sum((1,2,3))
        base = (scene.ref[frames]-scene.ref[0]).square().sum((1,2,3))
        result = dict(keep=scene.keep,frames=frames,dx=dx.numpy(),history=history,
                      images=images.numpy(),zero=scene.zero.numpy(),errors=errors.numpy(),
                      base=base.numpy(),params=param.numpy())
        if slots:
            result['speed'] = speed.numpy()
        return result


def train(asset, clip, out):
    out.mkdir()
    scene = Scene(asset,clip)
    kernel = graph(scene.x.numpy())
    for mode in MODES:
        result = fit(scene,mode,kernel)
        np.savez_compressed(out/f'{mode}.npz',**result)
        print(out.name,mode,round(result['base'].sum(),3),round(result['errors'].sum(),3),
              int((np.linalg.norm(result['dx'][-1],axis=1)>.05).sum()),flush=True)


if __name__ == '__main__':
    train(*map(Path,sys.argv[1:]))
