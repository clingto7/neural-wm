"""Offline only. No path from held evaluation to the operator."""
import argparse
import json
from pathlib import Path
import time

from m31_world import file_hash
from m33 import clip_loss, load_clip
from m36 import verify
from probe_stream import commands


def predict(initial, models, clip, solver='legacy'):
    import torch

    def render(model):
        return clip_loss(model['world'],clip,model['belief']['values'],weights=(1.,1.),pixels=True,solver=solver)

    mask, depth, target, measured, valid = render(initial)
    norm = (target*valid).sum()
    if not norm or not valid.sum():
        raise ValueError('no valid visible held foreground')

    def metric(m,d):
        return dict(mask=float(((m-target).square()*valid).sum()/norm),
                    depth_m2=float(((d-measured).square()*valid).sum()/valid.sum()))

    pairs = [render(model)[:2] for model in models]
    return dict(initial=metric(mask,depth),single=metric(*pairs[0]),
                multi=metric(*(torch.stack(group).mean(0) for group in zip(*pairs))),
                individual=[metric(*pair) for pair in pairs])


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('frozen',type=Path)
    p.add_argument('receipt')
    p.add_argument('held',type=Path)
    args = p.parse_args()
    saved = json.loads(args.frozen.read_text())
    verify(saved)
    if saved['sha256'] != args.receipt:
        raise ValueError('operator receipt mismatch')
    key = file_hash(args.held)
    if key != '6e5b99293bc8fc5cf2c3cb6f3aa63abbbd9804a561e429b33c08ea4de49769c1':
        raise ValueError('not the predeclared development holdout')
    for step in saved['history']:
        diag = step['result']['diagnostics']
        if (key == diag['evidence']['segment_sha256'] or
                diag['decision']['command'] == list(commands('held'))[1:3]):
            raise ValueError('overlapping intervention')
    torch.set_num_threads(1)
    start = time.monotonic()
    clip = load_clip(args.held)
    solver = saved.get('refinement',{}).get('solver','legacy')
    with torch.no_grad():
        scores = predict(saved['initial'][0], saved['models'], clip, solver)
        if len(saved['models']) > 1:
            scores["unupdated_multi"] = predict(saved['initial'][0], saved['initial'], clip, solver)["multi"]
        else:
            del scores["multi"]
    print(json.dumps(dict(solver=solver,receipt=args.receipt,held=key,frames=clip['frame_ids'].tolist(),
                          times_s=clip['times'].tolist(),encoder_indices=clip['indices'].tolist(),
                          scores=scores,torch=str(torch.__version__),wall_s=time.monotonic()-start),
                     allow_nan=False))


if __name__ == '__main__':
    main()
