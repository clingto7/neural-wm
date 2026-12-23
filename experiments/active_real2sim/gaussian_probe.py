"""Choose the second sweep using only post-first-probe public estimates."""
from itertools import combinations
import numpy as np
import torch

from inertial import rollout
from m33 import rotation
from m34 import digest, motions
from m35 import _path


def dispersion(states,points):
    """Pairwise RMS displacement of corresponding Gaussian centres, metres."""
    tracks=[]
    for xy,yaw in states:
        tracks.append(points @ rotation(yaw).transpose(-1,-2) + xy[:,None,:])
    return [float((a-b).square().sum(-1).mean().sqrt()) for a,b in combinations(tracks,2)]


@torch.no_grad()
def select(models,poses,cloud):
    if len(models)<2 or len(poses)!=len(models):
        raise ValueError('need multiple paired hypotheses')
    world=models[0]['world']
    if any(m['world']!=world for m in models) or digest(cloud)!=world['visual_sha256']:
        raise ValueError('unmatched geometry')
    points=torch.tensor(cloud,dtype=torch.float64)[:,:2]
    if not len(points) or not torch.isfinite(points).all():
        raise ValueError('invalid Gaussian positions')
    # Share a starting pose across rollouts. Pre-existing pose disagreement
    # should not give information credit to an action that misses the object.
    poses=np.asarray(poses)
    origin=poses[:,:2,2].mean(0)
    direction=poses[:,:2,0].mean(0)
    norm=np.linalg.norm(direction)
    if not np.isfinite(norm) or norm<1e-6:
        raise ValueError('ambiguous orientation')
    c,s=direction/norm
    rot=np.array([[c,-s],[s,c]])
    boxes=torch.tensor(world['boxes_m'],dtype=torch.float64)
    start=torch.tensor([0.,0.,world['origin_m'][2]],dtype=torch.float64)
    candidates=[]
    for y in (.042,-.010,.010,.025,.055,.070,.090):
        xy=[.065,y]
        path=_path(motions(True,xy),10)
        path[:,:2]=(path[:,:2]-origin)@rot
        tcp=torch.from_numpy(path)
        # 10 Hz from the start of the horizontal stroke through retraction.
        states=[]
        for m in models:
            samples=rollout(boxes,start,tcp,m['belief']['values'])[315:601:10]
            pos,yaw=zip(*samples)
            states.append((torch.stack(pos),torch.stack(yaw)))
        pairs=dispersion(states,points)
        if not np.isfinite(pairs).all():
            raise ValueError('invalid probe forecast')
        candidates.append(dict(xy=xy,pair_rms_m=pairs,score_m=float(np.mean(pairs))))
    winner=max(range(len(candidates)),key=lambda i:candidates[i]['score_m'])
    return dict(models_sha256=digest(models),origin_m=origin.tolist(),yaw_rad=float(np.arctan2(s,c)),
                candidates=candidates,winner=winner)
