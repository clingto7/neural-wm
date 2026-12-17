"""Offline evaluator. All truth access happens here, after prediction."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation


def evaluate(folder, mode, result, field="poses"):
    with np.load(folder/f'truth-{"multi" if mode == "onecam" else mode}.npz') as data:
        labels, ref = data['labels'], data['poses']
    with np.load(result) as data:
        pred, q, pivots = data['labels'], data[field], data['pivots']
        init = data['initial']
    moving = np.ptp(ref[:, :, :3],axis=1).max(1) > 1e-6
    target = np.where(np.isin(labels,1+np.flatnonzero(moving)),labels,0)
    modes = np.unique(pred[pred>0])
    ids = np.unique(target[target>0])
    def iou(a,b):
        return float(np.sum(a & b)/max(1,np.sum(a | b)))
    rows = dict(count=len(modes), expected=len(ids), moving=int((pred>0).sum()),
                false_positive=int(((pred>0)&(target==0)).sum()),
                initial_iou=iou(init>0,target>0), moving_iou=iou(pred>0,target>0), tracks=[])
    if not len(ids) or not len(modes):
        return rows
    overlap = np.array([[iou(pred==i,target==j) for j in ids] for i in modes])
    for a,b in zip(*linear_sum_assignment(-overlap)):
        i,j = modes[a]-1, ids[b]-1
        # Compare inferred transform acting on the true initial reference point.
        # Its identity and coordinates are not inputs to the tracker.
        rot = Rotation.from_rotvec(q[:,i,3:])
        position = q[:,i,:3] + rot.apply(ref[j,0,:3]-pivots[i])
        dist = 100*np.linalg.norm(position-ref[j,:,:3],axis=1)
        true_rot = Rotation.from_quat(np.roll(ref[j,:,3:],-1,axis=1))
        angle = np.degrees((rot.inv()*true_rot*true_rot[0].inv()).magnitude())
        rows['tracks'].append(dict(iou=float(overlap[a,b]), cm=float(np.sqrt(np.mean(dist**2))),
                                   max_cm=float(dist.max()), rotation_deg=float(angle.mean())))
    return rows


def prediction(root, out, mode):
    # Freeze fitted parameters, then predict the unseen direction. A direct
    # simulator contact is used to delimit evaluation only.
    state = json.loads((out/f'belief-{mode}.json').read_text())
    w = np.load(out/f'membership-{mode}.npz')
    action = json.loads((root/'reverse/action.json').read_text())
    assert action['kind']=='impulse_N_s' and action['split']=='dev'
    t = np.load(out/f'track-impulse-{mode}.npz')['t']
    predictions = {}
    for key, params in [('default',dict(mass=.30,g=[0.,0.,-9.81])),
                        ('fixed',state['fixed']),('revised',state['revised']),('shifted',state['shifted'])]:
        dv = np.array(action['vector'])/params['mass']
        predictions[key] = t[:,None]*dv + .5*t[:,None]**2*params['g']
    with np.load(root/'reverse'/f'truth-{"multi" if mode == "onecam" else mode}.npz') as data:
        ref = data['poses'][0,:,:3]
        valid = t*data['hz'] <= data['hits'][0]
        moving = data['labels'] > 0
    results = dict(frames=np.flatnonzero(valid).tolist())
    for name,p in predictions.items():
        error = p[valid] - (ref[valid]-ref[0])
        results[name+'_cm'] = float(100*np.sqrt(np.mean(np.sum(error**2,axis=1))))
    for field in ('prior','weights'):
        scores = np.zeros(len(moving))
        scores[w['ids']] = w[field]
        results[field+'_iou'] = float((moving & (scores>=.5)).sum()/(moving | (scores>=.5)).sum())
        results[field+'_mae_moving'] = float(1-scores[moving].mean())
    return results


if __name__ == '__main__':
    root, out = map(Path,sys.argv[1:])
    report = {}
    for path in sorted(out.glob('track-*.npz')):
        _, name, mode = path.stem.split('-')
        row = report[path.stem] = evaluate(root/name, mode, path)
        row['outline'] = evaluate(root/name, mode, path, 'outline')['tracks']
        print(name,mode,row['count'],row['expected'],row['false_positive'],
              [[round(v,4) for v in x.values()] for x in row['tracks']])
    for mode in ('mono','multi','onecam'):
        report[mode] = prediction(root,out,mode)
        print(mode, report[mode])
    (out/'scores.json').write_text(json.dumps(report,indent=2,allow_nan=False))
