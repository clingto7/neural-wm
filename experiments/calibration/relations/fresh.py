"""Fresh inputs. Same coarse motion evidence and the same pose fit per partition."""
from pathlib import Path
import sys
import numpy as np
from motion import graph,fit
from evidence import scene
from group import assign
from rigid import fit_rigid
from appearance import refine

FRESH = ('tilted','rigid_pair','floor','tandem')


def compare(src,out):
    out.mkdir()
    s = scene(src)
    velocity = fit(s,'smooth',graph(s.x.numpy()))['params']
    soft = fit(s,'slots',graph(s.x.numpy()))
    logits = np.column_stack((np.zeros(len(s.x)),soft['params']))
    labels = logits.argmax(1).astype('i4')
    unique = np.unique(labels[labels>0])
    hard = np.zeros_like(labels)
    for k,i in enumerate(unique,1):
        hard[labels==i] = k
    losses = refine(s)
    for mode in ('geometry','slots2','slots4','soft','links'):
        ids = hard if mode=='soft' else assign(s.x.numpy(),velocity,mode,tau=.55)
        result = fit_rigid(s,ids)
        np.savez_compressed(out/f'{mode}.npz',**result,appearance_loss=losses)
        print(src.name,mode,np.bincount(ids),flush=True)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    out = root/'fresh'
    out.mkdir()
    for name in FRESH:
        compare(root/'unseen'/name,out/name)
