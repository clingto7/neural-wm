"""Optional pre-reveal model check using only the two public probes."""
import tempfile
from pathlib import Path
import math
import torch

from m33 import load_clip, clip_loss
from m34 import stitch


def split_clips(a,b):
    both=stitch(a,b)
    # Integrate both probes, but only score new observations after the seam.
    return a,{k:(v if k=='tcp' else v[len(a['frames']):]) for k,v in both.items()}


def decide(before,after):
    if len(before)!=2 or len(after)!=2 or not all(math.isfinite(x) for x in before+after):
        raise ValueError('need two finite scores per model')
    return all(y<=x for x,y in zip(before,after)) and sum(after)<sum(before)


@torch.no_grad()
def guarded(initial,models,clips):
    if len(initial)!=len(models) or not models:
        raise ValueError('unpaired hypotheses')
    def scores(m):
        return [float(clip_loss(m['world'],clip,m['belief']['values'],solver='impulse',
                                weights=(1.,625.),renderer='soft')[0]) for clip in clips]
    selection=[]
    evidence=[]
    for base,new in zip(initial,models):
        if base['world']!=new['world']:
            raise ValueError('geometry changed')
        before,after=scores(base),scores(new)
        keep=decide(before,after)
        selection.append(new if keep else base)
        evidence.append(dict(before=before,after=after,keep=keep))
    return selection,evidence


def check_streams(initial,models,segments):
    if len(segments)!=2:
        raise ValueError('guard requires two probes')
    clips=[]
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'segment'
        for lines in segments:
            path.write_text(''.join(lines))
            clips.append(load_clip(path))
    return guarded(initial,models,split_clips(*clips))
