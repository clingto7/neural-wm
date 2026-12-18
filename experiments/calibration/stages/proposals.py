"""6I. Validate motion hypotheses against additional RGB frame differences."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

import gs

CHECK = (3,5,6,9,10,11)


def bounds(x,ids):
    boxes = []
    for i in range(1,int(ids.max())+1):
        a,b = np.quantile(x[ids==i],[.01,.99],axis=0)
        boxes.append(dict(id=i, count=int((ids==i).sum()), center=((a+b)/2).tolist(),
                          half_extents=((b-a)/2).tolist()))
    return boxes


@torch.no_grad()
def propose(state,clip,t,paths,visible):
    from gsplat import rasterization
    video,(view,k) = clip
    x,q,s,o,c = gs.fields(state)
    h,w = video.shape[1:3]
    backdrop = video[[0,1,2,4,8,12]].quantile(.5,dim=0)
    def render(y):
        image,alpha,_ = rasterization(y,q,s,o,c,view,k,w,h,near_plane=.04,packed=False)
        return image[0]+(1-alpha[0])*backdrop
    zero = render(x)
    energy = (video[list(CHECK)]-video[0]).square().sum((0,3))
    def support(mask):
        # Candidate's compositing weight at frame zero, including occluders.
        color = mask[:,None].to(x.dtype)
        weight = rasterization(x,q,s,o,color,view,k,w,h,near_plane=.04,packed=False)[0]
        # Normalize by its isolated projection to penalize initially hidden splats.
        isolated = rasterization(x[mask],q[mask],s[mask],o[mask],color[mask],
                                 view,k,w,h,near_plane=.04,packed=False)[0]
        numerator = (weight[0,:,:,0]*energy).sum()
        return float(numerator/(isolated.sum()*energy.mean()).clamp_min(1e-12))
    def cost(v):
        return float(sum(((render(x+v*float(t[f]-t[0]))-zero)
                          -(video[f]-video[0])).square().sum() for f in CHECK))
    base = float((video[list(CHECK)]-video[0]).square().sum())
    best = np.zeros(len(x),dtype=np.int32)
    result = dict(stationary=base, source='none', score=base, trials={})
    for key,path in paths.items():
        with np.load(path) as a:
            groups = a['links']
            velocities = a['velocity'][a['ids']]
        owners = np.zeros_like(groups)
        speed = torch.zeros_like(x)
        gains,ratios = [],[]
        for i in range(1,int(groups.max())+1):
            select = groups==i
            move = torch.zeros_like(x)
            mask = torch.as_tensor(select,device=x.device)
            move[mask] = x.new_tensor(velocities[select].mean(0))
            gain = base-cost(move)
            gains.append(gain)
            ratios.append(support(mask) if visible else None)
            if gain>0 and (not visible or ratios[-1]>1):
                owners[select] = owners.max()+1
                speed += move
        score = cost(speed) if owners.any() else base
        result['trials'][key] = dict(gains=gains,ratios=ratios,score=score)
        if score < result['score']:
            best = owners
            result.update(source=key,score=score)
    result['entities'] = bounds(x.cpu().numpy(),best)
    return best,result


def main(obs,root,out,mode='replay'):
    assert mode in ('replay','visible')
    out.mkdir()
    manifest = {}
    for folder in sorted(root.iterdir()):
        state = torch.load(folder/'reconstruction.pt',map_location='cuda',weights_only=True)['state']
        for path in sorted(folder.glob('clip-*-raw.npz')):
            name = path.stem[5:-4]
            video = obs/folder.name/f'clip-{name}.npz'
            with np.load(video) as a:
                t = a['t']
            paths = {k:folder/f'clip-{name}-{k}.npz' for k in ('raw','fill')}
            ids,info = propose(state,gs.camera(video,'cuda'),t,paths,mode=='visible')
            info['asset'] = folder.name
            np.savez_compressed(out/f'{name}.npz',owners=ids)
            manifest[name] = info
            print(name,info['source'],np.bincount(ids)[1:],flush=True)
    (out/'entities.json').write_text(json.dumps(manifest,allow_nan=False,indent=2))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:4]),*sys.argv[4:])
