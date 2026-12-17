"""Frozen diagnostics. Simulator labels, poses and second camera only here."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from render import Scene
from motion import MODES, FRAMES


def reference(folder,keep,frames):
    with np.load(folder/'truth-multi.npz') as data:
        labels = data['labels'][keep]
        q = data['poses']
    with np.load(folder/'multi.npz') as data:
        x = data['xyz_m'][keep].astype(float)
    ref = np.zeros((len(frames),*x.shape))
    for k,path in enumerate(q,1):
        ids = labels==k
        r = Rotation.from_quat(np.roll(path[:,3:],-1,axis=1))
        dr = (r[frames]*r[0].inv()).as_matrix()
        ref[:,ids] = ((x[ids]-path[0,:3]) @ dr.transpose(0,2,1)
                      +path[frames,None,:3]-x[ids])
    return ref,labels


def score_motion(folder, out):
    other = Scene(folder/'multi.npz',folder/'view1.npz')
    gt,labels = reference(folder,other.keep,FRAMES)
    dynamic = np.linalg.norm(gt[-1],axis=1)>.05
    report = {}
    for mode in MODES:
        with np.load(out/f'{mode}.npz') as data:
            np.testing.assert_array_equal(other.keep,data['keep'])
            np.testing.assert_array_equal(data['frames'],FRAMES)
            dx = data['dx']
            assert np.isfinite(dx).all()
            predicted = np.linalg.norm(dx[-1],axis=1)>.05
            fp = int(np.sum(predicted & ~dynamic))
            score = dict(fp=fp,positive=int(dynamic.sum()),tp=int(np.sum(predicted&dynamic)),
                         static_cm=rmse(dx[:,labels==0]),max_cm=100*np.linalg.norm(dx,axis=2).max())
            if dynamic.any():
                cross = sum(other.residual(other.x+torch.tensor(row),t).square().sum()
                            for row,t in zip(dx,FRAMES))
                base = (other.ref[FRAMES]-other.ref[0]).square().sum()
                error = dx-gt
                score.update(initial_cm=rmse(gt[:,dynamic]),iou=score['tp']/(score['positive']+fp),cm=rmse(error[:,dynamic]),
                             total_cm=rmse(error)*np.sqrt(len(labels)/dynamic.sum()),
                             train_drop=1-data['errors'].sum()/data['base'].sum(),
                             other_drop=float(1-cross/base),
                             final_mean=dx[-1,dynamic].mean(0).tolist(),
                             target_mean=gt[-1,dynamic].mean(0).tolist())
            else:
                assert score['max_cm'] < .1, score
            report[mode] = score
            print(folder.name,mode,score['positive'],score['tp'],fp,
                  np.round([score.get(k,0.) for k in ('iou','cm','total_cm','train_drop','other_drop')],3))
    return report


def rmse(e):
    return float(100*np.sqrt(np.mean(np.sum(e**2,axis=-1))))


def score_physics(base,root):
    report = {}
    for name in ('impulse','velocity','reverse'):
        with np.load(base/name/'truth-multi.npz') as data:
            q = data['poses'][0]
            tick = int(data['hits'][0])
            assert tick >= 13*32 and tick < 30*32
        with np.load(root/'control'/f'{name}.npz') as data:
            err = {key:rmse(v[:,:3]-q[:,:3]) for key,v in data.items()}
            err.update(first_contact_tick=tick)
            report[name] = err
            print(name,err)
    return report


if __name__ == '__main__':
    base,root = map(Path,sys.argv[1:])
    report = dict(physics=score_physics(base,root),motion={})
    for name in ('translation','still','pair','impulse','bent'):
        src = root/'cases'/name if name=='translation' else base/name
        report['motion'][name] = score_motion(src,root/'motion'/name)
    (root/'scores.json').write_text(json.dumps(report,indent=2,allow_nan=False))
