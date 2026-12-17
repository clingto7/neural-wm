"""Replay the same joint updates. Score motion with or without uncovered background."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from adaptive import gs, Fit, CASES, FRAMES, START, solver, setup, params


@torch.no_grad()
def background(state,ids,clip):
    from gsplat import rasterization
    video,(v,k) = clip
    h,w = video.shape[1:3]
    fixed = [field[~ids] for field in gs.fields(state)]
    _,alpha,_ = rasterization(*fixed,v,k,w,h,packed=False,near_plane=.04)
    return alpha[0,...,0]>=.5


@torch.no_grad()
def scores(fit,mask):
    poses,_ = fit.simulate(fit.delta)
    row = {}
    for key,x in [('moving',fit.state),('frozen',fit.initial)]:
        r = fit.residual(x,poses)
        if key=='moving':
            row['full'] = float(r.square().mean())
        err = r[:len(FRAMES)].square().mean(-1)
        row[key] = float(err.mean())
        row[key+'_covered'] = float(err[:,mask].mean())
    return row


def main(source,out):
    root = source/'room'
    run = solver()
    ckpt = torch.load(source/'cuda/reconstruction.pt',map_location='cuda',weights_only=True)
    original = ckpt['state']
    with np.load(root/'control/membership.npz') as data:
        ids = torch.as_tensor(data['labels']>0,device='cuda')
    binding = ids,original[0].new_tensor(START)
    raw = gs.camera(root/'control/clip.npz','cuda')
    static = [gs.camera(root/f'static/{i}.npz','cuda') for i in range(3)]
    action = json.loads((root/'control/action.json').read_text())
    report = {}
    for case in CASES:
        initial,clip,_ = setup(case,original,ids,raw,static[0][0])
        mask = background(initial,ids,clip)
        fit = Fit(run,action,binding,clip,static,initial)
        log = []
        for step in range(65):
            if step:
                fit.step(step-1)
            if step%4==0:
                log.append(dict(step=step,p=params(fit.delta).tolist(),errors=scores(fit,mask)))
        selected = {k:min(log,key=lambda x:x['errors'][k])['step'] for k in log[0]['errors']}
        report[case] = dict(mask_fraction=float((~mask).float().mean()),log=log,picks=selected)
        print(case,selected,flush=True)
    (out/'coverage.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
