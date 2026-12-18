"""6I single-body bridge. This step may use action and a collision model, never labels."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from full_clip import Fit, gs, train, impact_solver
from dynamics import START
from proposals import bounds


def main(work,action_file,out,*variants):
    source = work/'discovery/impulse/reconstruction.pt'
    state = torch.load(source,map_location='cuda',weights_only=True)['state']
    folder = work/'observations/impulse'
    clip = gs.camera(folder/'clip-impulse.npz','cuda')
    static = [gs.camera(folder/f'{i}.npz','cuda') for i in range(3)]
    action = json.loads(action_file.read_text())
    with np.load(work/'proposals/impulse.npz') as data:
        groups = data['owners']
    entities = bounds(state[0].cpu().numpy(),groups)
    if len(entities)!=1:
        raise ValueError(f'Single-body experiment requires one proposal, got {len(entities)}')
    body = entities[0]
    out.mkdir(exist_ok=True)
    for variant in variants or ('binding','center','extent'):
        assert variant in ('binding','center','extent')
        center = START.tolist() if variant=='binding' else body['center']
        radius = float(np.median(body['half_extents'])) if variant=='extent' else .12
        proxy = dict(center=center,radius=radius)
        run = impact_solver(proxy=proxy)
        binding = torch.as_tensor(groups==body['id'],device='cuda'),state[0].new_tensor(center)
        fit = Fit(run,action,binding,clip,static,state)
        result = train(fit,None,'J_aligned')
        result.update(proxy=proxy,entity=body,action=action)
        (out/f'{variant}.json').write_text(json.dumps(result,allow_nan=False,indent=2))
        gs.save_state(out/f'{variant}.pt',fit.state,[])
        print(variant,proxy,result['history'][-1]['after'],result['final_mse'],flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:4]),*sys.argv[4:])
