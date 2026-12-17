"""Private generator. Only the RGB camera and anonymous asset go to the learner."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'one_ball'))
from capture import EYES, View


def controls(root, dest):
    dest.mkdir()
    folder = root/'pair'
    view = View(EYES[0])
    with np.load(folder/'truth-multi.npz') as data:
        poses, labels = data['poses'], data['labels']
    with np.load(folder/'view0.npz') as data:
        rgb0, times = data['rgb'][0], data['t']
    for name, mover in [('left',0),('right',1),('late',0)]:
        path = dest/name
        path.mkdir()
        q = poses.copy()
        q[1-mover] = q[1-mover,0]
        if name == 'late':
            q = q[:,np.maximum(0,np.arange(len(times))-18)]
        frames = []
        for pair in q.transpose(1,0,2):
            z, rgb = view.depth.astype('f4'), view.bg.copy()
            for pose in pair:
                c, d = view.render(pose)
                ok = d < z
                z[ok],rgb[ok] = d[ok],c[ok]
            frames.append(rgb)
        np.testing.assert_array_equal(frames[0],rgb0)
        np.savez_compressed(path/'view0.npz',rgb=frames,t=times,V=view.V,K=view.K)
        (path/'multi.npz').write_bytes((folder/'multi.npz').read_bytes())
        np.savez_compressed(path/'truth-multi.npz',poses=q,labels=labels)


if __name__ == '__main__':
    controls(*map(Path,sys.argv[1:]))
