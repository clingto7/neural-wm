"""What changes if the same static visual refinement precedes motion discovery?"""
from pathlib import Path
import numpy as np
import sys
from evidence import scene,folder
from fresh import FRESH
from group import assign
from motion import fit,graph
from appearance import refine
from rigid import fit_rigid

DEV = ('split','joined','translation','pair','bent','slide','still')


def run(base,root,kind):
    out = root/kind
    out.mkdir()
    for name in (*FRESH,*DEV):
        src = root/'unseen'/name if name in FRESH else folder(base,root,name)
        (out/name).mkdir()
        s = scene(src)
        loss = refine(s)
        v = fit(s,'smooth',graph(s.x.numpy()))['params']
        modes = ('links','slots2') if kind=='early' else ('relative',)
        for mode in modes:
            ids = assign(s.x.numpy(),v,mode,tau=.80 if mode=='relative' else .55)
            result = fit_rigid(s,ids)
            np.savez_compressed(out/name/f'{mode}.npz',**result,appearance_loss=loss)
            print(name,mode,np.bincount(ids),flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
