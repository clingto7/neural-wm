"""Generate presentation arrays from frozen worlds. No optimization."""
from pathlib import Path
import sys
import numpy as np
import torch
from calibrate import positions
from render import Scene


@torch.no_grad()
def replay(base,root):
    control = root/'control'
    s = Scene(base/'impulse/multi.npz',base/'reverse/view0.npz',pitch=.025,down=2)
    with np.load(control/'world.npz') as data:
        np.testing.assert_array_equal(data['keep'],s.keep)
        ids = torch.from_numpy(data['member'])
        rgb = torch.from_numpy(data['rgb'])
    frames = {'reference':s.ref.numpy()}
    with np.load(control/'reverse.npz') as paths:
        for key,q in paths.items():
            frames[key] = torch.stack([s.render(positions(s,ids,t),rgb)
                                       for t in torch.tensor(q)]).numpy()
    np.savez_compressed(root/'reverse_view.npz',**frames)

    src = root/'cases/translation'
    views = {}
    for i in [0,1]:
        scene = Scene(src/'multi.npz',src/f'view{i}.npz')
        views[f'reference{i}'] = scene.ref[12].numpy()
        for key in ['free','smooth','slots']:
            with np.load(root/'motion'/'translation'/f'{key}.npz') as data:
                assert data['frames'][-1]==12
                np.testing.assert_array_equal(scene.keep,data['keep'])
                x = scene.x+torch.from_numpy(data['dx'][-1])
                views[f'{key}{i}'] = scene.render(x).numpy()
    np.savez_compressed(root/'motion_view.npz',**views)


if __name__ == '__main__':
    replay(*map(Path,sys.argv[1:]))
