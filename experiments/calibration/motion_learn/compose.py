"""Combine frozen responses from two single-intervention clips. No joint clip access."""
from pathlib import Path
import sys
import numpy as np
from graph import components, neighbors


def responses(root, name, graph):
    with np.load(root/'baseline'/f'{name}.npz') as data:
        if data['poses'].shape[1] != 1:
            raise ValueError('This test requires one fitted transform per demonstration')
        q = data['poses'][:,0]
        pivot = data['pivots'][0]
        fields = {'b2':(data['labels']>0).astype(float)}
    with np.load(root/'fits'/f'{name}.npz') as f:
        fields['diffusion'] = f['diffusion']
        fields['component'] = components(f['independent'],f['visible'],graph)
    with np.load(root/'temporal'/f'{name}.npz') as f:
        fields.update({key:f[key] for key in f.files if key.startswith('balanced_')})
    return fields, q, pivot


def compose(root):
    with np.load(root/'controls/touchA/multi.npz') as data:
        xyz = data['xyz_m']
    with np.load(root/'controls/touchB/multi.npz') as data:
        np.testing.assert_array_equal(xyz,data['xyz_m'])
    graph = neighbors(xyz)
    a,qa,pa = responses(root,'touchA',graph)
    b,qb,pb = responses(root,'touchB',graph)
    result = {}
    for key in a:
        # Row signature = response to A, response to B. Membership is
        # conditional on the interventions being independent and exclusive.
        signature = np.stack((a[key],b[key]),axis=1)
        result[key] = np.where(signature.max(1)>.5,1+signature.argmax(1),0)
    np.savez_compressed(root/'composition.npz',xyz=xyz,poses=np.stack((qa,qb),1),
                        pivots=np.stack((pa,pb)),**result)


if __name__ == '__main__':
    compose(Path(sys.argv[1]))
