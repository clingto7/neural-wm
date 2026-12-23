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


def projected_mask(xyz,frame):
    """Approximate projected support of the cloud after the tool retracts."""
    h,w=frame['rgb']['shape'][:2]
    view=np.linalg.inv(frame['world_T_camera'])
    camera=np.einsum('ij,kj->ik',xyz,view[:3,:3])+view[:3,3]
    if not np.isfinite(camera).all() or np.any(camera[:,2]<=.04):
        return None
    uv=np.einsum('ij,kj->ik',camera,frame['K'])
    u,v=np.rint(uv[:,:2]/uv[:,2:]).astype(int).T
    if np.any((u<1)|(v<1)|(u>=w-1)|(v>=h-1)):
        return None
    mask=np.zeros((h,w),bool)
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            mask[v+dy,u+dx]=True
    return mask


def separation(masks):
    if any(m is None for m in masks):
        return None
    return min(float((a^b).sum()/(a|b).sum()) for a,b in combinations(masks,2))


@torch.no_grad()
def select(models,poses,cloud,*,camera=None):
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
        masks=[]
        for m in models:
            trajectory=rollout(boxes,start,tcp,m['belief']['values'])
            if camera is not None:
                end,angle=trajectory[-1]
                xyz=np.array(cloud,dtype=float)[:,:3].copy()
                xyz[:,:2]=np.einsum('ij,kj->ik',(points@rotation(angle).T+end).numpy(),rot)+origin
                xyz[:,2]+=world['origin_m'][2]
                masks.append(projected_mask(xyz,camera))
            samples=trajectory[315:601:10]
            pos,yaw=zip(*samples)
            states.append((torch.stack(pos),torch.stack(yaw)))
        pairs=dispersion(states,points)
        if not np.isfinite(pairs).all():
            raise ValueError('invalid probe forecast')
        candidates.append(dict(xy=xy,pair_rms_m=pairs,score_m=float(np.mean(pairs))))
        if camera is not None:
            candidates[-1]['min_mask_distance']=separation(masks)
    metric='score_m' if camera is None else 'min_mask_distance'
    eligible=[i for i,c in enumerate(candidates) if c[metric] is not None]
    if not eligible:
        raise ValueError('no fully visible forecast')
    winner=max(eligible,key=lambda i:candidates[i][metric])
    return dict(models_sha256=digest(models),origin_m=origin.tolist(),yaw_rad=float(np.arctan2(s,c)),
                candidates=candidates,winner=winner)
