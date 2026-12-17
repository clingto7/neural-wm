"""Evaluate the frozen composition on the synchronous split. No fitting here."""
import sys
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def check(root):
    with np.load(root/'composition.npz') as data:
        state = dict(data)
    xyz = state.pop('xyz')
    poses,pivots = state.pop('poses'),state.pop('pivots')
    with np.load(root/'controls/split/multi.npz') as data:
        np.testing.assert_array_equal(xyz,data['xyz_m'])
    with np.load(root/'controls/split/truth-multi.npz') as data:
        truth, paths = data['labels'],data['poses']
    assert np.allclose(paths[:,:,3:],[1,0,0,0])
    # Labels follow generator order here. Establish correspondence by the
    # directly specified intervention, never a post-hoc best-label permutation.
    for i,name in enumerate(('touchA','touchB')):
        with np.load(root/f'controls/{name}/truth-multi.npz') as ref:
            np.testing.assert_array_equal(paths[i],ref['poses'][i])
            np.testing.assert_array_equal(truth,ref['labels'])
    report = {}
    for method,group in state.items():
        union = (truth>0)|(group>0)
        x = xyz[union]
        true_xyz = np.broadcast_to(x,(len(poses),*x.shape)).astype(float).copy()
        pred = true_xyz.copy()
        ious = []
        for i,pivot in enumerate(pivots):
            active = group[union]==i+1
            member = truth[union]==i+1
            ious.append(float((active&member).sum()/(active|member).sum()))
            true_xyz[:,member,:] += (paths[i,:,:3]-paths[i,0,:3])[:,None]
            q = poses[:,i]
            r = Rotation.from_rotvec(q[:,3:]).as_matrix()
            pred[:,active,:] = (x[active]-pivot) @ r.transpose(0,2,1) + q[:,None,:3]
        err = ((pred-true_xyz)**2).sum(2)
        cm = float(100*np.sqrt(err.sum()/len(err)/(truth>0).sum()))
        wrong = int(((group!=truth)&(truth>0)).sum())
        report[method] = dict(iou=ious,mean_iou=float(np.mean(ious)),cm=cm,wrong=wrong)
        print(method,np.round(ious,4),round(cm,3),wrong)
    metadata = json.loads((root/'scores.json').read_text())
    assert len(metadata)==12
    assert all(v['fp']==0 for v in metadata['still']['methods'].values())
    for name in ('touchA','touchB','split'):
        assert metadata[name]['positive']>0
    (root/'composition.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    check(Path(sys.argv[1]))
