"""Refit the same frozen coarse partition with more of the original RGB-D points."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import torch
from rigid import fit_rigid,transform
from evidence import scene,folder,Scene,SCENES


def run(base,root):
    output = root/'fine'
    output.mkdir()
    for name in ('translation','pair','split','joined','transfer','bent','slide'):
        src = folder(base,root,name)
        coarse = scene(src)
        fine = Scene(src/'multi.npz',src/'view0.npz',pitch=.025,down=2)
        nearest = cKDTree(coarse.x.numpy()).query(fine.x.numpy())[1]
        (output/name).mkdir()
        for mode in ('geometry','slots2','links'):
            with np.load(root/f'rigid/{name}/{mode}.npz') as f:
                labels = f['groups']
                np.testing.assert_array_equal(coarse.keep,f['keep'])
            if not labels.any():
                continue
            result = fit_rigid(fine,labels[nearest])
            # Compare at identical points. Apply the fine fit to the original
            # coarse points about the same centers used during the fine fit.
            params,centers = [torch.from_numpy(result[k]) for k in ('params','centers')]
            active = np.flatnonzero(labels)
            idx = torch.tensor(labels[active]-1,dtype=torch.long)
            dx = torch.zeros(len(result['frames']),len(labels),3)
            for k,t in enumerate(result['frames']):
                dx[k,active] = transform(coarse.x[active],centers,idx,params,coarse.t[t])
            result.update(keep=coarse.keep,groups=labels,dx=dx.numpy())
            np.savez_compressed(output/name/f'{mode}.npz',**result)
            print(name,mode,np.round(params.numpy()[:,:3],3).tolist(),flush=True)


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
