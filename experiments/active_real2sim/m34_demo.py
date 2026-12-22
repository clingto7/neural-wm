"""Live stream method, recorded continuous replay, or frozen held comparison."""
import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np

from m31_world import file_hash
from m34 import SCALES, digest, interact
from m33 import clip_loss, load_clip


def score(artifact, held):
    import torch
    torch.set_num_threads(1)
    if (artifact['version'] != 'm34-1' or len(artifact['history']) != 2 or
            any(step['status'] == 'invalid' for step in artifact['history']) or
            digest(artifact['final']) != artifact['model_sha256']):
        raise ValueError('expected completed frozen M34 run')
    key = file_hash(held)
    if key in [artifact['public_sha256'], *(s['segment_sha256'] for s in artifact['history'])]:
        raise ValueError('held capture overlaps exploration')
    clip = load_clip(held)
    result = dict(held_sha256=key, frames=clip['frame_ids'].tolist(), times_s=clip['times'].tolist(),
                  encoder_indices=clip['indices'].tolist(), torch=str(torch.__version__))
    with torch.no_grad():
        for label in ('initial', 'final'):
            model = artifact[label]
            loss, trajectory = clip_loss(model['world'], clip, model['belief']['values'])
            result[label] = dict(loss=float(loss), predicted_se2=trajectory.tolist(),
                                 model_sha256=digest(model))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    for name in ('live', 'replay'):
        cmd = modes.add_parser(name)
        cmd.add_argument('snapshot', type=Path)
        if name == 'replay':
            cmd.add_argument('continuous', type=Path)
        cmd.add_argument('output', type=Path)
        cmd.add_argument('--open', nargs='+', choices=SCALES)
    cmd = modes.add_parser('held')
    cmd.add_argument('artifact', type=Path)
    cmd.add_argument('held', type=Path)
    args = parser.parse_args()
    if args.mode == 'held':
        result = score(json.loads(args.artifact.read_bytes()), args.held)
        result['frozen_sha256'] = file_hash(args.artifact)
        print(json.dumps(result, allow_nan=False))
        return
    initial = json.loads(args.snapshot.read_bytes())
    if args.open:
        initial['belief']['opened'] = args.open
    with args.output.open('x') as out:
        if args.mode == 'live':
            result = interact(initial, sys.stdin, sys.stdout)
        else:
            with args.continuous.open() as stream:
                result = interact(initial, stream)
                if result['history'][-1]['status'] != 'invalid' and stream.readline():
                    raise ValueError('expected seven continuous replies')
        result.update(mode=args.mode, snapshot_sha256=file_hash(args.snapshot),
                      python=platform.python_version(), numpy=np.__version__,
                      method_sha256=file_hash(Path(__file__).with_name('m34.py')))
        json.dump(result, out, allow_nan=False)
    if result['history'][-1]['status'] == 'invalid':
        raise SystemExit('invalid evidence; see retained artifact')


if __name__ == '__main__':
    main()
