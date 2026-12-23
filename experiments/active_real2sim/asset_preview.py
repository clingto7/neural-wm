"""Export re-rendered predictions for a fixed saved fit. No optimizer or scoring."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from m33 import load_clip,clip_loss


@torch.no_grad()
def preview(saved,clip):
    model=saved['final']
    world=model['world']
    _,poses,_=clip_loss(world,clip,model['belief']['values'],solver=saved['solver'],
                        renderer=saved['renderer'],weights=saved['weights'])
    frames=clip['frames']
    if saved['renderer']=='splat':
        from splat_loss import render
        rgb=render(world,frames,poses)[...,:3]
    elif saved['renderer']=='raster':
        from raster_loss import _project,_context,_smooth
        import nvdiffrast.torch as dr
        v,f,(h,w),res=_project(world,frames,poses)
        pos=v.to(device='cuda',dtype=torch.float32).contiguous()
        tri=torch.as_tensor(f,device=pos.device,dtype=torch.int32)
        raster,_=dr.rasterize(_context(pos.device),pos,tri,resolution=list(res))
        smooth=_smooth(world,dr,pos,tri,raster)[:,:h,:w]
        mask,height=smooth.unbind(-1)
        rgb=torch.stack([mask*.25,height/.05,mask*.95],-1)
    else:
        raise ValueError('expected splat or raster fit')
    return dict(rgb=(rgb.clamp(0,1)*255).round().byte().cpu().numpy(),
                indices=clip['frame_ids'],poses=poses.numpy(),time_s=clip['times'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('fit','log','output'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    data=preview(json.loads(args.fit.read_text()),load_clip(args.log))
    with args.output.open('xb') as f:
        np.savez_compressed(f,**data)
