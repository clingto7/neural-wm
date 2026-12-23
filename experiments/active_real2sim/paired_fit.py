"""Public-only paired identification. Train accepts no deployment or held files."""
import argparse
import json
from pathlib import Path
import tempfile
import torch

from m31_operator import Reconstruction
from m32 import initialize
from m33 import load_clip
from m34 import digest, stitch
from public_asset import gaussians
from geometry_ab import compact
from splat_loss import render
from trial_assets import reduce_segment
from visual_refine import fit, PLANAR, EXTRA


def export(trace):
    replies=[]
    commands=[]
    with trace.open() as stream:
        for record in map(json.loads,stream):
            event,d=record['event'],record['data']
            if event=='request':
                if d['op']=='end_exploration':
                    break
                commands.append(d)
            elif event=='reply':
                replies.append(d)
        else:
            raise ValueError('missing exploration boundary')
    sweep=['sense','trajectory','trajectory','sense']
    if [x['op'] for x in commands]!=['sense']+2*sweep or len(replies)!=9:
        raise ValueError('expected two uninterrupted sweeps')
    clips=[reduce_segment([json.dumps(x)+'\n' for x in replies[i:i+4]]) for i in (1,5)]
    return dict(pair=[replies[0][k] for k in ('top','wrist')],commands=commands,clips=clips)


def appearance(world,pair,views,steps=12):
    """Fit bounded RGB on two static cameras, then freeze it before dynamics."""
    pose=torch.eye(3,device='cuda')
    pose[:2,2]=pose.new_tensor(world['origin_m'][:2])
    base=pose.new_tensor(world['splats'])[:,3:].contiguous()/255
    colors=base.clone().requires_grad_()
    opt=torch.optim.Adam([colors],lr=.025)
    targets=[(pose.new_tensor(rgb)/255,torch.as_tensor(mask,device='cuda'))
             for rgb,mask,_ in views]
    losses=[]
    best=float('inf')
    for i in range(steps+1):
        opt.zero_grad()
        errors=[]
        for frame,(target,mask) in zip(pair,targets):
            image=render(world,[frame],pose[None],colors=colors)[0]
            errors.append((image[mask][:,:3]-target[mask]).square().mean())
        loss=torch.stack(errors).mean()+.01*(colors-base).square().mean()
        if not torch.isfinite(loss):
            raise ValueError('invalid color loss')
        losses.append([float(x.detach()) for x in errors])
        if float(loss.detach())<best:
            best=float(loss.detach())
            chosen=i
            rgb=colors.detach().clone()
        if i<steps:
            loss.backward()
            opt.step()
            with torch.no_grad():
                colors.clamp_(0,1)
    return [p[:3]+c for p,c in zip(world['splats'],(rgb*255).tolist())],dict(
        view_mse=losses,selected=chosen)


def train(data):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        builder=Reconstruction(root)
        pair=data['pair']
        builder(dict(zip(('top','wrist'),pair)))
        world=compact(builder.world)
        clips=[]
        for i,lines in enumerate(data['clips']):
            path=root/f"segment{i}"
            path.write_text(''.join(lines))
            clips.append(load_clip(path))
    clip=stitch(*clips)
    world['pair_sha256']=digest(pair)
    cloud,views,_=gaussians(pair,world)
    tuned,stats=appearance(dict(world,splats=cloud),pair,views)
    result=dict(source=digest(data),world=world,appearance=stats,cloud=tuned,
                frames=clip['frame_ids'].tolist(),torch=str(torch.__version__),arms={})
    for name,points,renderer,extra in [('raw',cloud,'splat',False),('color',tuned,'splat',False),
                                       ('extended',tuned,'splat',True),('rgb_l1',tuned,'splat_l1',False)]:
        belief=initialize(world,mass=.22,opened=list(PLANAR)+(list(EXTRA) if extra else []),
                          values=dict(com_x=0.,com_y=0.,table_friction=.4,tool_friction=.45),
                          bounds=dict(com_x=[-.045,.045],com_y=[-.06,.05],
                                      table_friction=[.12,.8],tool_friction=[.1,.9],mass=[.1,.5]))
        fitted,_,info=fit(dict(world,splats=points),belief,clip,solver='impulse',renderer=renderer)
        result['arms'][name]=dict(initial=belief,final=fitted,visual=digest(points),fit=info)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['export','train'])
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    result=export(args.source) if args.mode=='export' else train(json.loads(args.source.read_text()))
    with args.out.open('x') as stream:
        json.dump(result,stream,allow_nan=False)
