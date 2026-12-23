"""Frozen RGB-D surface Gaussians, differentiated through rigid motion."""
import numpy as np
import torch

from m33_depth import observation
from target_client import decode_camera


def render(world,frames,transforms,*,colors=None):
    from gsplat import rasterization
    cloud=torch.as_tensor(world['splats'],device='cuda',dtype=torch.float32)
    xyz=cloud[:,:3]
    rgb=cloud[:,3:].contiguous()/255 if colors is None else colors
    q=cloud.new_zeros((len(xyz),4))
    q[:,0]=1
    scale=cloud.new_full(xyz.shape,.0026)
    alpha=cloud.new_full((len(xyz),),.85)
    images=[]
    for frame,T in zip(frames,transforms.to(cloud)):
        h,w=frame['rgb']['shape'][:2]
        K=cloud.new_tensor(frame['K'])
        K[:2,2]+=.5  # gsplat samples half-integer pixel centres
        V=cloud.new_tensor(np.linalg.inv(frame['world_T_camera']))
        if T.shape == (3, 4):
            # M4: isotropic splats, free rigid-body transform in world metres.
            means = xyz @ T[:, :3].T + T[:, 3]
        else:
            xy=xyz[:,:2] @ T[:2,:2].T+T[:2,2]
            means=torch.cat((xy,xyz[:,2:]+world['origin_m'][2]),1)
        image,a,_=rasterization(means,q,scale,alpha,rgb,V[None],K[None],w,h,
                                packed=False,near_plane=.04,render_mode='RGB+D')
        images.append(torch.cat((image[0],a[0]),-1))
    return torch.stack(images).to(transforms)


def loss(world,clip,transforms,weights,*,rgb_only=False):
    frames=clip['frames']
    image=render(world,frames,transforms)
    obs=[observation(world,f) for f in frames]
    stride=max(1,int(np.ceil(max(image.shape[1:3])/80)))
    rgba=image[:,::stride,::stride].flatten(1,2)
    mask=rgba[...,4]
    def field(name):
        return transforms.new_tensor(np.stack([o[name] for o in obs]))
    valid,target=field('valid'),field('foreground')
    norm=(target*valid).sum().clamp_min(1)
    silhouette=((mask-target).square()*valid).sum()/norm
    table=(world['origin_m'][2]-field('eye')[:,2:3])/field('ray')[...,2]
    depth=(((rgba[...,3]+(1-mask)*table)-field('depth')).square()*valid).sum()/valid.sum().clamp_min(1)
    rgb=transforms.new_tensor(np.stack([decode_camera(f)[0][::stride,::stride] for f in frames]))
    color=((rgba[...,:3]-rgb.flatten(1,2)*target[...,None]/255).square().mean(-1)*valid).sum()/norm
    objective=weights[0]*silhouette+weights[1]*depth+color
    if rgb_only:
        # PIN-WM rendering_loss_batch reduction on CHW inputs (sum / channels).
        # Use the same visibility and foreground processing as the RGB-D arm.
        delta=(rgba[...,:3]-rgb.flatten(1,2)*target[...,None]/255)*valid[...,None]
        objective=delta.abs().mean((1,2)).sum()/3
        color=objective
    return objective,transforms,dict(
        mask=silhouette,depth_m2=depth,rgb=color,counts=[o['counts'] for o in obs])
