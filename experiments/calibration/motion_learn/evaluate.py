"""Offline evaluation; no scoring path in the learner."""
from pathlib import Path
import json
import sys
import numpy as np
from graph import neighbors, components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def distance(xyz, track, truth, labels):
    # Reuse frozen B2 transforms; only the moving selection changes.
    # No oracle matching in the prediction. This is reconstruction, not rollout.
    seed = track['labels']>0
    proposed = np.full(len(xyz),-1)
    if seed.any():
        nn = cKDTree(xyz[seed]).query(xyz)[1]
        proposed = track['labels'][seed][nn]-1
    error = np.zeros(len(xyz))
    for k,p in enumerate(track['pivots']):
        idx = np.flatnonzero(proposed==k)
        if not len(idx):
            continue
        # The error for each moved point is only needed on the union of methods.
        q = track['poses'][:,k]
        pred = Rotation.from_rotvec(q[:,3:]).as_matrix() @ (xyz[idx]-p).T+q[:,:3,None]
        delta = pred-xyz[idx].T
        for group in np.unique(labels[idx]):
            if not group:
                continue
            which = labels[idx]==group
            path = truth[group-1]
            rot = Rotation.from_quat(np.roll(path[:,3:],-1,axis=1))
            delta[:, :, which] -= ((rot*rot[0].inv()).as_matrix() @
                (xyz[idx[which]]-path[0,:3]).T + path[:,:3,None]-xyz[idx[which]].T)
        error[idx] = (delta**2).sum(1).mean(0)
    rest = np.zeros(len(xyz))
    for i, path in enumerate(truth,1):
        m = labels==i
        rot = Rotation.from_quat(np.roll(path[:,3:],-1,axis=1))
        delta = (rot*rot[0].inv()).as_matrix() @ (xyz[m]-path[0,:3]).T+path[:,:3,None]-xyz[m].T
        rest[m] = (delta**2).sum(1).mean(0)
    error[proposed<0] = rest[proposed<0]
    return error, rest


def score(base, root, name):
    extra = (root/'controls'/name).exists()
    inputs = (root/'controls' if extra else base/'data')/name
    path = root/'baseline'/f'{name}.npz' if extra else base/'fit'/f'track-{name}-onecam.npz'
    with np.load(path) as f:
        track = dict(f)
    with np.load(inputs/'truth-multi.npz') as data:
        labels, truth = data['labels'], data['poses']
    with np.load(inputs/'multi.npz') as data:
        xyz = data['xyz_m']
    with np.load(root/'fits'/f'{name}.npz') as data:
        estimates = dict(data)
    with np.load(root/'temporal'/f'{name}.npz') as data:
        estimates.update(dict(data))
    moving = np.ptp(truth[:,:,:3],axis=1).max(1)>1.e-6
    positive = np.isin(labels,1+np.flatnonzero(moving))
    unseen = np.ones(len(labels),bool)
    unseen[estimates.pop('visible')] = False
    estimates['b2'] = (track['labels']>0).astype(float)
    # A local, training-free reference using the same continuous ray score.
    visible = np.flatnonzero(~unseen)
    graph = neighbors(xyz)
    for name2, field in [('component','independent'), ('alltime','time0')]:
        estimates[name2] = components(estimates[field],visible,graph)
    dist, j = cKDTree(xyz[visible]).query(xyz,distance_upper_bound=.25)
    j = np.minimum(j,len(visible)-1)
    estimates['nearest'] = estimates['independent'][visible[j]]*(dist < .25)
    # Evaluate transformed points only where at least one method predicts motion.
    keep = positive | np.logical_or.reduce([v>.5 for v in estimates.values()])
    errors = None
    if positive.any():
        short = dict(track,labels=track['labels'][keep])
        errors = distance(xyz[keep],short,truth,labels[keep])
    output = {}
    for key, value in estimates.items():
        assert value.shape==labels.shape and np.isfinite(value).all()
        active = value>.5
        row = dict(tp=int((active&positive).sum()),fp=int((active&~positive).sum()),
                   wrong_static=int((active&~positive&(labels>0)).sum()))
        if positive.any():
            residual = np.where(active[keep],*errors)
            row.update(net_cm=float(100*np.sqrt(residual.sum()/positive.sum())),
                       iou=float((positive&active).sum()/(positive|active).sum()),
                       unseen_recall=float(active[positive&unseen].mean()),
                       xyz_cm=float(100*np.sqrt(np.where(active[keep],*errors)[positive[keep]].mean())))
        output[key] = row
    return dict(positive=int(positive.sum()),unseen=int((positive&unseen).sum()),methods=output)


def summary(report):
    for name,r in report.items():
        print(name,r['positive'],r['unseen'],end=' ')
        methods = r['methods']
        for k in ('b2','independent','nearest','diffusion','xyz','joint','smooth','component','alltime','balanced','time'):
            rows = [v for m,v in methods.items() if m.split('_')[0]==k]
            print(k,np.round(np.mean([[v.get('iou',0),v['fp'],v.get('xyz_cm',0)] for v in rows],0),3),end=' ')
        print()


if __name__ == '__main__':
    base,root = map(Path,sys.argv[1:])
    report = {path.stem:score(base,root,path.stem) for path in sorted((root/'fits').glob('*.npz'))}
    summary(report)
    (root/'scores.json').write_text(json.dumps(report,indent=2,allow_nan=False))
