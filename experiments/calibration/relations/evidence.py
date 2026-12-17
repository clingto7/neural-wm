"""One common fit for every grouping hypothesis. Reads only XYZ/RGB and camera 0."""
from pathlib import Path
import sys
import numpy as np
from motion import fit,graph,Scene

SCENES = ('split','joined','pair','translation','bent','still','slide')


def folder(base, root, name):
    return (root/'cases' if name in ('translation','split','joined','slide','transfer') else base)/name


def scene(src):
    return Scene(src/'multi.npz',src/'view0.npz')


def evidence(src,out):
    s = scene(src)
    res = fit(s,'smooth',graph(s.x.numpy()))
    np.savez_compressed(out,keep=res['keep'],velocity=res['params'],dx=res['dx'])
    print(src.name,np.round(res['errors'].sum(),3),flush=True)


if __name__ == '__main__':
    base,root = map(Path,sys.argv[1:])
    path=root/'evidence'
    path.mkdir()
    for name in SCENES:
        evidence(folder(base,root,name),path/f'{name}.npz')
