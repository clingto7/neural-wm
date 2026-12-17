"""Fit a separate motion field per clip. Inputs: unordered XYZ/RGB and one RGB camera."""
from pathlib import Path
import sys
import numpy as np
from graph import neighbors, diffuse
import torch
from torch import nn

torch.set_num_threads(1)
SEEDS = (13, 29, 47)
PENALTY = .0064


def rays(xyz, frames, matrix):
    # Point z-buffer. Only the nearest sample receives direct RGB supervision.
    h, w = frames.shape[1:3]
    p = xyz.astype(float) @ matrix[:, :3].T + matrix[:, 3]
    x, y = np.floor(p[:, :2]/np.maximum(p[:, 2:],1e-8)).astype(int).T
    j = np.flatnonzero((p[:, 2]>0)&(x>=0)&(x<w)&(y>=0)&(y<h))
    j = j[np.argsort(p[j, 2])]
    _, first = np.unique(y[j]*w+x[j],return_index=True)
    ids = j[first]
    obs = torch.from_numpy(frames[:,y[ids],x[ids]]).float()/255
    # Fit a per-ray constant background under a robust RGB penalty.
    bg = obs.mean(0)
    for _ in range(10):
        w = ((obs-bg).square().mean(-1,keepdim=True)+.01**2).rsqrt()
        bg = (w*obs).sum(0)/w.sum(0)
    return ids, obs[0], bg


def field(seed, features, ids, first, bg, graph=None):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(features.size(1),32),nn.SiLU(),
                        nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))
    optim = torch.optim.Adam(net.parameters(),lr=.015)
    # Importance sampling, with replacement. All rays retain nonzero probability.
    energy = (first-bg).square().mean(1)
    pdf = (energy/(energy.mean()+1e-8)+1)
    pdf /= pdf.sum()
    batch = torch.multinomial(pdf, 160*512,replacement=True).reshape(160,-1)
    # Account for the severe class imbalance of persistent vs transient rays.
    # This tilted loss is shared by the independent per-ray reference.
    log = []
    for k,j in enumerate(batch):
        pts = ids[j]
        p = net(features[pts]).flatten().sigmoid()
        rgb = p[:,None]*first[j]+(1-p[:,None])*bg[j]
        loss = (rgb-first[j]).square().mean() + PENALTY*p.square().mean()
        # Penalize unconstrained extrapolation anywhere in the 3-D asset.
        other = torch.randint(len(features),(512,))
        loss = loss + .004*net(features[other]).sigmoid().square().mean()
        if graph is not None:
            # Regularize on points near sampled rays and on random unseen rows.
            a = torch.cat([pts,other])
            b = graph[a,torch.randint(graph.size(1),(len(a),))]
            pair = net(features[torch.cat([a,b])]).flatten().sigmoid()
            loss = loss + .02*(pair[:len(a)]-pair[len(a):]).square().mean()
        optim.zero_grad()
        loss.backward()
        if k in (0,59,119,159):
            log.append((k,loss.item(),sum(float(x.grad.square().sum()) for x in net.parameters())**.5))
        optim.step()
    with torch.no_grad():
        prob = torch.cat([net(x).flatten().sigmoid() for x in features.split(8192)]).numpy()
    return prob, net.state_dict(), log


def train(asset, clip, out):
    with np.load(asset) as f:
        xyz, rgb = f['xyz_m'], f['rgb']
    with np.load(clip) as f:
        ids, first, bg = rays(xyz,f['rgb'],f['K']@f['V'][:3])
    graph = neighbors(xyz)
    energy = (first-bg).square().mean(1).numpy()
    independent = np.zeros(len(xyz),dtype='f4')
    independent[ids] = energy/(energy+PENALTY)
    ans = dict(visible=ids, independent=independent,
               diffusion=diffuse(independent[ids],ids,graph))
    x = torch.from_numpy(np.column_stack([xyz, (rgb-.5)*2])).float()
    states = {}
    for method,values in [('xyz',x[:,:3]),('joint',x),('smooth',x)]:
        for seed in SEEDS:
            key = f'{method}_{seed}'
            prob,state,log = field(seed,values,torch.from_numpy(ids),first,bg,
                                   torch.from_numpy(graph) if method=='smooth' else None)
            ans[key] = prob
            states[key] = dict(weights=state,log=log)
    torch.save(states,out.with_suffix('.pt'))
    np.savez_compressed(out,**ans)
    print(out.stem,len(ids),[(k,int((v>.5).sum())) for k,v in ans.items() if not k.endswith(('29','47'))],flush=True)


if __name__ == '__main__':
    train(*map(Path,sys.argv[1:]))
