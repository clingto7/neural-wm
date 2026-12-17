"""6F offline diagnostic only. Replace motion with simulator reference poses."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from adaptive import gs, START, FRAMES, solver


@torch.no_grad()
def render(x, binding, cam, q):
    from gsplat import rasterization
    xyz,quat,scale,opacity,rgb = gs.fields(x)
    xyz,quat = gs.place(xyz,quat,binding[0],q,binding[1])
    ref,(v,k) = cam
    h,w = ref.shape[-3:-1]
    img,alpha,_ = rasterization(xyz,quat,scale,opacity,rgb,v,k,w,h,packed=False,near_plane=.04)
    return img[0],alpha[0,...,0]


def read(path):
    return json.loads(path.read_text())


def state(path):
    return torch.load(path,weights_only=True,map_location='cuda')['state']


@torch.no_grad()
def measure(source,out):
    room = source/'room'
    clip = gs.camera(room/'control/clip.npz','cuda')
    with np.load(room/'control/membership.npz') as data:
        ids = torch.as_tensor(data['labels']>0,device='cuda')
    binding = ids,clip[0].new_tensor(START)
    with np.load(room/'test/impulse.npz') as data:
        ref = clip[0].new_tensor(data['poses'][0])
    action = read(room/'control/action.json')
    scores = read(out/'evaluation.json')['clean']
    run = solver()
    initial = state(source/'cuda/reconstruction.pt')
    torch.testing.assert_close(render(initial,binding,clip,ref[0])[0],
                               gs.render(initial,clip,ref[0],binding))
    # Fix the coverage partition once, independent of the candidate being scored.
    target = clip[0][list(FRAMES)]
    def frames(x,q):
        return torch.stack([gs.render(x,clip,q[i],binding) for i in FRAMES])
    hole = torch.stack([render(initial,binding,clip,ref[i])[1]<.5 for i in FRAMES])
    result = dict(frames=FRAMES,low_alpha_pixel_fraction=hole.float().mean().item())
    def metrics(x,q):
        err = (frames(x,q)-target).square().mean(-1)
        return dict(mse=err.mean().item(), low_alpha_sse_fraction=(err[hole].sum()/err.sum()).item(),
                    covered_mse=err[~hole].mean().item())
    result['initial_reference'] = metrics(initial,ref)
    for name in ('joint32','joint64','adaptive'):
        row = scores[name]
        q = clip[0].new_tensor(run(np.array(row['parameters']),action)[0])
        if name=='adaptive':
            x = state(out/'clean.pt')
        else:
            # 6D snapshots match the repeated 6F baselines up to CUDA rounding.
            saved = source/'cuda/clean'/name
            np.testing.assert_allclose(read(saved.with_suffix('.json')),row['parameters'],atol=1.e-4)
            x = state(saved.with_suffix('.pt'))
        result[name] = dict(fitted=metrics(x,q),reference=metrics(x,ref),
                            frozen_visual=metrics(initial,q))
    print(json.dumps(result,indent=2,allow_nan=False))
    (out/'residuals.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    measure(*map(Path,sys.argv[1:]))
