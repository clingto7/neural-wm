"""Fit one train sweep or evaluate a frozen M33 snapshot."""
import argparse
import json
from pathlib import Path
import platform

import numpy as np

from m31_world import file_hash
from m32 import snapshot, update
from m33 import clip_loss, load_clip


def main(argv=None):
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    fit = commands.add_parser('fit')
    score = commands.add_parser('score')
    for cmd in (fit, score):
        cmd.add_argument('snapshot', type=Path)
        cmd.add_argument('public_log', type=Path)
    fit.add_argument('output', type=Path)
    fit.add_argument('--steps', type=int, default=4, choices=range(1, 21))
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    saved = json.loads(args.snapshot.read_text())
    if saved['version'] != 'm32-1':
        raise ValueError('unsupported snapshot')
    world, belief = saved['world'], saved['belief']
    digest = file_hash(args.public_log)
    if args.command == 'score':
        if saved['m33']['version'] != 'm33-1' or digest == saved['m33']['input_sha256']:
            raise ValueError('score requires frozen M33 and a distinct held sweep')
    clip = load_clip(args.public_log)
    info = dict(version='m33-1', input_sha256=digest, snapshot_sha256=file_hash(args.snapshot),
                frames=clip['frame_ids'].tolist(), times_s=clip['times'].tolist(),
                encoder_indices=clip['indices'].tolist(), python=platform.python_version(),
                numpy=np.__version__, torch=torch.__version__)
    values = belief['values']
    if args.command == 'score':
        with torch.no_grad():
            loss, transforms = clip_loss(world, clip, values)
        return dict(info, loss=float(loss), transforms=transforms.tolist())
    scales = dict(table_friction=.05, tool_friction=.05, com_x=.001, com_y=.001)
    names = belief['opened']
    if not names or set(names)-scales.keys():
        raise ValueError('open only planar friction or planar CoM parameters')
    delta = torch.zeros(len(names), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=1.)
    history = []
    best = None
    for step in range(args.steps+1):
        active = {n: (values[n]+delta[i]*scales[n]).clamp(*belief['bounds'][n])
                  for i,n in enumerate(names)}
        loss, transforms = clip_loss(world, clip, dict(values, **active))
        if not torch.isfinite(loss):
            raise ValueError('nonfinite train loss')
        record = dict(loss=loss.item(), parameters={n:v.item() for n,v in active.items()})
        history.append(record)
        if best is None or record['loss'] < history[best]['loss']:
            best = step
        if step < args.steps:
            optimizer.zero_grad()
            loss.backward()
            record['gradient'] = {n:delta.grad[i].item()/scales[n] for i,n in enumerate(names)}
            optimizer.step()
    chosen = history[best]
    frozen = snapshot(world, update(belief, chosen['parameters']))
    frozen['m33'] = dict(info, history=history, before=history[0]['loss'],
                         after=chosen['loss'], selected_step=best)
    with args.output.open('x') as out:
        json.dump(frozen, out, allow_nan=False)
    return frozen['m33']


if __name__ == '__main__':
    print(json.dumps(main(), allow_nan=False))
