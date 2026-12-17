"""Fit movement as a per-world continuous field through temporal RGB persistence."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from learn import rays, SEEDS


def train(asset, clip, out):
    with np.load(asset) as f:
        xyz = f['xyz_m']
    with np.load(clip) as f:
        frames = f['rgb']
        ids, first, bg = rays(xyz, frames, f['K']@f['V'][:3])
        p = xyz[ids].astype(float) @ f['V'][:3,:3].T + f['V'][:3,3]
        uv = p @ f['K'].T
        x,y = np.floor(uv[:,:2]/uv[:,2:]).astype(int).T
        observed = torch.from_numpy(frames[:,y,x]).float()/255
    # Eliminating the time dimension here is exact for squared persistence
    # residuals. Every frame contributes, including changes late in the clip.
    E = (observed[1:]-first).square().mean((0,2))
    ans, states = {}, {}
    idx = torch.from_numpy(ids)
    coord = torch.from_numpy(xyz)
    coord = (coord-coord.mean(0))/coord.square().mean().sqrt()
    for name,e in [('balanced',(bg-first).square().mean(1)),('time',E)]:
        uncoupled = np.zeros(len(xyz), dtype='f4')
        uncoupled[ids] = (e/(e+.0064)).numpy()
        ans[name+'0'] = uncoupled
        # Mix biased and uniform proposals, then restore a uniform objective.
        pdf = (1+e/(1e-8+e.mean()))
        pdf /= pdf.sum()
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(3,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))
            opt = torch.optim.Adam(net.parameters(),lr=.025)
            batch = torch.multinomial(pdf, 240*768, replacement=True).reshape(240,-1)
            for j in batch:
                w = 1/(len(pdf)*pdf[j])
                other = torch.randint(len(coord),(512,))
                score = net(coord[torch.cat([idx[j],other])]).flatten().sigmoid()
                q = score[:len(j)]
                loss = (w*(e[j]*(1-q)**2 + .0064*q.square())).mean()
                loss = loss + .003*score[len(j):].square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            key = f'{name}_{seed}'
            with torch.no_grad():
                ans[key] = torch.cat([net(x).flatten().sigmoid() for x in coord.split(8192)]).numpy()
            states[key] = net.state_dict()
    torch.save(states,out.with_suffix('.pt'))
    np.savez(out,**ans)
    print(out.stem,[int((x>.5).sum()) for x in ans.values()],flush=True)


if __name__ == '__main__':
    base,root = map(Path,sys.argv[1:])
    out = root/'temporal'
    out.mkdir()
    for file in sorted((root/'fits').glob('*.npz')):
        d = root/'controls'/file.stem
        if not d.exists():
            d = base/file.stem
        train(d/'multi.npz',d/'view0.npz',out/file.name)
