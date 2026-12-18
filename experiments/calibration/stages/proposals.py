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
def propose(state,clip,t,paths):
    from gsplat import rasterization
    video,(view,k) = clip
    x,q,s,o,c = gs.fields(state)
    h,w = video.shape[1:3]
    backdrop = video[[0,1,2,4,8,12]].quantile(.5,dim=0)
    def render(y):
        image,alpha,_ = rasterization(y,q,s,o,c,view,k,w,h,near_plane=.04,packed=False)
        return image[0]+(1-alpha[0])*backdrop
    zero = render(x)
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
        gains = []
        for i in range(1,int(groups.max())+1):
            select = groups==i
            move = torch.zeros_like(x)
            move[torch.as_tensor(select,device=x.device)] = x.new_tensor(velocities[select].mean(0))
            gain = base-cost(move)
            gains.append(gain)
            if gain>0:
                owners[select] = owners.max()+1
                speed += move
        score = cost(speed) if owners.any() else base
        result['trials'][key] = dict(gains=gains,score=score)
        if score < result['score']:
            best = owners
            result.update(source=key,score=score)
    result['entities'] = bounds(x.cpu().numpy(),best)
    return best,result


def main(obs,root,out):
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
            ids,info = propose(state,gs.camera(video,'cuda'),t,paths)
            info['asset'] = folder.name
            np.savez_compressed(out/f'{name}.npz',owners=ids)
            manifest[name] = info
            print(name,info['source'],np.bincount(ids)[1:],flush=True)
    (out/'entities.json').write_text(json.dumps(manifest,allow_nan=False,indent=2))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
