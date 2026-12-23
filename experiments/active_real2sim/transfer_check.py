"""Post-freeze diagnostics only. Common depth-mask scorer for public push replays."""
import argparse
import json
from pathlib import Path
import torch

from m31_world import file_hash
from m33 import load_clip
from m36 import verify
from m36_score import predict
from m34 import digest


def variant(before,after,fields):
    """Substitute only the named entries. No fitting or model selection."""
    values=dict(before['belief']['values'])
    for k in fields:
        values[k]=after['belief']['values'][k]
    return dict(before,belief=dict(before['belief'],values=values))


@torch.no_grad()
def compare(model,log):
    saved=json.loads(model.read_text())
    sha=file_hash(log)
    if 'models' in saved:
        verify(saved)
        if saved.get('refinement',{}).get('solver')!='impulse':
            raise ValueError('expected impulse fit')
        if any(s['result']['diagnostics']['evidence']['segment_sha256']==sha for s in saved['history']):
            raise ValueError('repeated segment')
        initial=saved['initial']
        first=saved['history'][0]['result']['models']
        final=saved['models']
        key=saved['sha256']
        scenarios=dict(initial=initial,first=first,joint=final)
        if 'guarded' in saved:
            scenarios['guarded']=saved['guarded']
    else:
        if sha==saved['train'] or saved['solver']!='impulse':
            raise ValueError('need a different public clip and impulse fit')
        initial,final=[saved['initial']],[saved['final']]
        key=digest(saved)
        scenarios=dict(initial=initial,first=final)
    for name in ('only_com_x','except_com_x'):
        scenarios[name]=[variant(a,b,['com_x'] if name=='only_com_x' else
                              set(b['belief']['values'])-{'com_x'}) for a,b in zip(initial,final)]
    clip=load_clip(log)
    scores={}
    for k,models in scenarios.items():
        scores[k]=predict(initial[0],models,clip,solver='impulse')['multi']
    return dict(model=key,clip=sha,frames=clip['frame_ids'].tolist(),scores=scores)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('log',type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(compare(**vars(args)),allow_nan=False))
