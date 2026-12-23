"""Static dual-view public measurements in the M31 object frame (metres)."""
import argparse
import json
from pathlib import Path
import numpy as np
from m31_world import build, select, file_hash
from target_client import decode_camera
from geometry_ab import compact
from mesh_asset import register
from m32 import snapshot, initialize


def samples(frame,world):
    rgb,d = decode_camera(frame)
    v,u = np.indices(d.shape)
    T = np.asarray(frame['world_T_camera'])
    rays = np.stack((u,v,np.ones_like(u)),-1) @ np.linalg.inv(frame['K']).T
    xyz = (rays*d[...,None]) @ T[:3,:3].T + T[:3,3] - world['origin_m']
    mask = np.zeros_like(d,dtype=bool)
    for x,y,z,X,Y,Z in world['boxes_m']:
        mask |= ((xyz >= [x-.003,y-.003,.008]) &
                 (xyz <= [X+.003,Y+.003,Z+.01])).all(-1)
    mask &= d>0
    if mask.sum()<10:
        raise ValueError('insufficient surface measurements')
    return rgb,mask,xyz[mask]


def generate(rgb,seed,weights,out,device,steps,resolution):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from mesh_world.reconstruct import segment
    import torch
    from PIL import Image
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    torch.manual_seed(42)
    mask=segment(dict(rgb=rgb[None,None]),weights/'sam',device,seed=seed)[0,0]
    rgba=Image.fromarray(np.dstack((rgb,mask.astype('uint8')*255)))
    rgba.save(out/'input.png')
    model=Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        str((weights/'hy').resolve()),device=device,
        dtype=torch.float32 if device=='cpu' else torch.float16)
    mesh=model(image=rgba,num_inference_steps=steps,guidance_scale=5.,
               octree_resolution=resolution)[0]
    mesh.export(out/'raw.glb')
    return mesh


def save(world,out,name):
    belief=initialize(world,mass=.2,opened=['table_friction'])
    (out/name).write_text(json.dumps(snapshot(world,belief),allow_nan=False))


def gaussians(pair,world):
    views=[samples(f,world) for f in pair]
    clouds=[v[2] for v in views]
    colors=np.concatenate([rgb[mask] for rgb,mask,_ in views])
    xyz=np.concatenate(clouds)
    # One coloured, isotropic Gaussian per observed 3 mm voxel.
    _,ids=np.unique(np.floor(xyz/.003),axis=0,return_index=True)
    splats=np.column_stack((xyz[ids],colors[ids])).tolist()
    return splats,views,clouds


def main(log,out,weights=None,device='cpu',steps=12,resolution=128,raw=None):
    out.mkdir()
    world=compact(build(log,out/'rows'))
    _,pair=select(log,world['line'],0)
    from m34 import digest
    world['pair_sha256']=digest(pair)
    splats,views,clouds=gaussians(pair,world)
    save(dict(world,splats=splats),out,'gaussian.json')
    print('gaussians',len(splats),'views',list(map(len,clouds)),flush=True)
    if raw:
        import trimesh
        mesh=trimesh.load(raw,force='mesh')
    elif weights:
        mesh=generate(*views[0][:2],weights,out,device,steps,resolution)
        raw=out/'raw.glb'
    else:
        return
    # Project onto the observed support face. Depth noise is larger than
    # the legacy register() 0.6 mm tolerance on synthetic noiseless images.
    h=np.median([np.quantile(c[:,2],.80) for c in clouds])
    tops=[c[abs(c[:,2]-h)<.005].copy() for c in clouds]
    for c in tops:
        c[:,2]=h
    asset,info=register(mesh,tops,all_axes=True)
    boxes=[[x-a,y-b,0.,x+a,y+b,h] for x,y,a,b in asset.boxes]
    np.savez_compressed(out/'metric.npz',vertices=asset.vertices+[0,0,h/2],faces=asset.faces)
    info.update(raw_sha256=file_hash(raw),faces=len(asset.faces),height_m=h)
    print(info,flush=True)
    proxy=dict(world,boxes_m=boxes,proxy='registered-hunyuan',registration=info)
    save(proxy,out,'mesh.json')
    surface=dict(vertices=(asset.vertices+[0,0,h/2]).tolist(),faces=asset.faces.tolist())
    save(dict(proxy,surface=surface),out,'surface.json')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('log',type=Path)
    p.add_argument('out',type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--weights',type=Path)
    group.add_argument('--raw',type=Path)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--resolution',type=int,default=128)
    main(**vars(p.parse_args()))
