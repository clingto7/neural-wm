"""Measure prediction transfer from probe one to two before the second update."""
import argparse
import json
from pathlib import Path
import tempfile
import torch

from m33 import load_clip
from probe_guard import guarded, split_clips
from m36 import verify
from m36_score import predict


def segments(trace):
    replies=[]
    with trace.open() as stream:
        for record in map(json.loads,stream):
            if record['event']=='request' and record['data']['op']=='end_exploration':
                break
            if record['event']=='reply':
                replies.append(record['data'])
    if len(replies)!=9:
        raise ValueError('expected one reconstruction and two public probes')
    clips=[]
    with tempfile.TemporaryDirectory() as root:
        path=Path(root)/'sweep'
        for i in [1,5]:
            path.write_text(''.join(json.dumps(x)+'\n' for x in replies[i:i+4]))
            clips.append(load_clip(path))
    return split_clips(*clips)


@torch.no_grad()
def check(root):
    saved=json.loads((root/'model').read_text())
    verify(saved)
    a,b=segments(root/'trace')
    selected,evidence=guarded(saved['initial'],saved['models'],[a,b])
    results={}
    for name,models in [('initial',saved['initial']),('first',saved['history'][0]['result']['models']),
                        ('joint',saved['models']),('guarded',selected)]:
        results[name]=[predict(models[0],models,c,solver='impulse')['multi'] for c in (a,b)]
    return dict(model=saved['sha256'],times_s=[c['times'].tolist() for c in (a,b)],errors=results,guard=evidence)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    torch.set_num_threads(1)
    print(json.dumps(check(p.parse_args().root),allow_nan=False))
