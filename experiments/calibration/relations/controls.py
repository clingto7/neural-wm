"""Partition sensitivity and static appearance ablation on the same initial input."""
from pathlib import Path
import sys
import numpy as np
from group import assign
from evidence import folder,scene,SCENES
from rigid import fit_rigid
from appearance import refine


def run(base,root):
    for sub in ('wide','static'):
        out = root/sub
        out.mkdir()
        for name in ('translation','pair','split','joined','transfer','bent','slide','still'):
            (out/name).mkdir()
            s = scene(folder(base,root,name))
            if sub=='static':
                loss = refine(s)
                print('frame 0',name,loss[0],loss[-1],flush=True)
            for mode in (('links',) if sub=='wide' else ('links','slots2','geometry')):
                if mode=='links' and sub=='wide' and name!='transfer':
                    with np.load(root/f'evidence/{name}.npz') as f:
                        ids = assign(s.x.numpy(),f['velocity'],'links',tau=.55)
                else:
                    source = 'wide' if mode=='links' else 'rigid'
                    prior = 'split' if name=='transfer' else name
                    with np.load(root/source/prior/f'{mode}.npz') as f:
                        ids = f['groups']
                result = fit_rigid(s,ids)
                if sub=='static':
                    result['appearance_loss'] = loss
                np.savez_compressed(out/name/f'{mode}.npz',**result)
                print(sub,name,mode,np.bincount(ids),np.round(result['params'][:,:3],2).tolist(),flush=True)


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
