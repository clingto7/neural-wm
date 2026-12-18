"""6I follow-up. Keep uncertain entities separate and retry unexplained clips."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from discover import evidence, gs, nodes, assign
from proposals import propose


def consensus(owners,raw,fill):
    """Match by stable Gaussian row. No assumed number of moving entities."""
    verified = np.zeros_like(owners)
    scores = []
    for i in range(1,int(owners.max())+1):
        a = owners==i
        def agreement(groups):
            seen = np.bincount(groups[a],minlength=int(groups.max())+1)
            union = a.sum()+np.bincount(groups)-seen
            return float(np.max(seen[1:]/union[1:],initial=0))
        scores.append(min(agreement(raw),agreement(fill)))
        if scores[-1]>.5:
            verified[a] = verified.max()+1
    return verified,scores


def window(clip,t,offset):
    video,camera = clip
    # Keep the original frame as the reference for the unassigned initial asset.
    section = video[offset:offset+13].clone()
    section[0] = video[0]
    return (section,camera),t[offset:offset+13]


def main(obs,discovery,initial,out):
    out.mkdir()
    manifest = json.loads((initial/'entities.json').read_text())
    for name,row in manifest.items():
        folder = discovery/row['asset']
        with np.load(initial/f'{name}.npz') as data:
            owners = data['owners']
        paths = {k:folder/f'clip-{name}-{k}.npz' for k in ('raw','fill')}
        row['offset'] = 0
        if not owners.any():
            state = torch.load(folder/'reconstruction.pt',map_location='cuda',weights_only=True)['state']
            centers,ids = nodes(state[0].cpu().numpy())
            video = obs/row['asset']/f'clip-{name}.npz'
            clip = gs.camera(video,'cuda')
            with np.load(video) as a:
                t = a['t']
            for start in range(6,len(t)-12,6):
                short,stamp = window(clip,t,start)
                paths = {}
                for fill in (False,True):
                    speed,_ = evidence(state,short,stamp,centers,ids,fill)
                    key = 'fill' if fill else 'raw'
                    path = paths[key] = out/f'{name}-{start}-{key}.npz'
                    np.savez_compressed(path,velocity=speed,ids=ids,
                                        links=assign(centers,speed,'links',.55)[ids])
                owners,attempt = propose(state,short,stamp,paths,True)
                if owners.any():
                    row.update(attempt,offset=start)
                    break
        with np.load(paths['raw']) as a, np.load(paths['fill']) as b:
            verified,row['agreement'] = consensus(owners,a['links'],b['links'])
        row['verified'] = int(verified.max())
        np.savez_compressed(out/f'{name}.npz',owners=owners,verified=verified)
        print(name,row['offset'],row['agreement'],row['verified'],flush=True)
    (out/'entities.json').write_text(json.dumps(manifest,allow_nan=False,indent=2))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
