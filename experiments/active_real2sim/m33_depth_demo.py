"""Fit mask and staged RGB-D supervision on one sweep, then score both frozen fits."""
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from m31_world import file_hash
from m32 import snapshot, update
from m33 import clip_loss, load_clip


def metrics(parts):
    return dict(mask=parts['mask'].item(), depth_m2=parts['depth_m2'].item(),
                counts=parts['counts'])


def fit(saved, clip, weights, steps, depth_start):
    import torch
    start = perf_counter()
    world, belief = saved['world'], saved['belief']
    names = belief['opened']
    scales = dict(table_friction=.05, tool_friction=.05, com_x=.001, com_y=.001)
    if not names or set(names)-scales.keys():
        raise ValueError('open only planar friction or planar CoM parameters')
    delta = torch.zeros(len(names), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=1.)
    history = []
    for step in range(steps+1):
        active = {n: (belief['values'][n]+delta[i]*scales[n]).clamp(*belief['bounds'][n])
                  for i,n in enumerate(names)}
        stage = (weights[0], weights[1] if step >= depth_start else 0.)
        loss, _, parts = clip_loss(world, clip, dict(belief['values'], **active), weights=stage)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite train objective')
        record = dict(metrics(parts), weights=stage, objective=loss.item(),
                      parameters={n:v.item() for n,v in active.items()})
        history.append(record)
        if step < steps and any(stage) and any(c['valid'] for c in parts['counts']):
            optimizer.zero_grad()
            loss.backward()
            if not torch.isfinite(delta.grad).all():
                raise ValueError('nonfinite train gradient')
            record['gradient'] = {n:delta.grad[i].item()/scales[n] for i,n in enumerate(names)}
            optimizer.step()
    best = min(range(len(history)), key=lambda i: weights[0]*history[i]['mask'] +
               weights[1]*history[i]['depth_m2'])
    frozen = snapshot(world, update(belief, history[best]['parameters']))
    return dict(history=history, selected_step=best, frozen=frozen, fit_s=perf_counter()-start)


def metadata(path, clip):
    return dict(sha256=file_hash(path), frames=clip['frame_ids'].tolist(),
                times_s=clip['times'].tolist(), encoder_indices=clip['indices'].tolist())


def main(argv=None):
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot','train','held'):
        p.add_argument(name, type=Path)
    p.add_argument('--steps', type=int, default=4, choices=range(1,21))
    p.add_argument('--depth-start', type=int, default=0)
    p.add_argument('--mask-weight', type=float, default=1.)
    p.add_argument('--depth-weight', type=float, default=625.)
    args = p.parse_args(argv)
    if not 0 <= args.depth_start < args.steps:
        raise ValueError('depth-start must designate an update step')
    if file_hash(args.train) == file_hash(args.held):
        raise ValueError('expected distinct train and held sweeps')
    torch.set_num_threads(1)
    saved = json.loads(args.snapshot.read_text())
    if saved['version'] != 'm32-1':
        raise ValueError('unsupported snapshot')
    train = load_clip(args.train)
    runs = {name: fit(saved, train, (args.mask_weight, dw), args.steps, args.depth_start)
            for name,dw in [('mask',0.), ('combined',args.depth_weight)]}
    held = load_clip(args.held)
    with torch.no_grad():
        _, _, baseline = clip_loss(saved['world'], held, saved['belief']['values'], weights=(1.,0.))
    for run in runs.values():
        start = perf_counter()
        frozen = run['frozen']
        with torch.no_grad():
            _, poses, parts = clip_loss(frozen['world'], held, frozen['belief']['values'],
                                        weights=(args.mask_weight,args.depth_weight))
        run['held'] = dict(metrics(parts), transforms=poses.tolist(), score_s=perf_counter()-start)
    return dict(version='m33-depth-1', python=platform.python_version(), numpy=np.__version__,
                torch=torch.__version__, snapshot_sha256=file_hash(args.snapshot), runs=runs,
                held_initial=metrics(baseline), train=metadata(args.train, train), held=metadata(args.held, held))


if __name__ == '__main__':
    print(json.dumps(main(), allow_nan=False))
