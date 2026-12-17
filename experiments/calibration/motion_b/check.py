"""Regression and observability checks for motion-b-v1."""
import json
from pathlib import Path
import tempfile
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from motion import infer
import dynamics
import torch


def check(root):
    data, out = root/'data', root/'fit'
    stats = json.loads((out/'scores.json').read_text())
    for mode in ('mono','multi'):
        for scene in ('velocity','impulse','bent','pair','still','crossing'):
            row = stats[f'track-{scene}-{mode}']
            assert row['count'] == row['expected']
            assert all(x['iou'] > .94 for x in row['tracks'])
            if not row['expected']:
                assert row['moving']==0
            if mode=='multi' and scene not in ('crossing','still'):
                assert max(t['cm'] for t in row['tracks']) < 2.
        assert stats[mode]['fixed_cm'] < stats[mode]['default_cm']
        for name in ('velocity','impulse'):
            with np.load(data/name/f'truth-{mode}.npz') as oracle:
                print(name,mode,'engine contact tick',oracle['hits'][0])
    assert stats['track-still-onecam']['moving']==0
    assert stats['track-impulse-onecam']['moving'] < stats['track-impulse-multi']['moving']
    # Identity rotations eliminate the COM term exactly. No translational
    # observation alone should produce a gradient through that term.
    tracks = []
    for name in ('velocity','impulse'):
        action,t,p,r,w,group = dynamics.read(data/name,out/f'track-{name}-multi.npz')
        tracks.append((action,t,p,torch.eye(3).expand_as(r),w,group))
    with np.load(data/'impulse/multi.npz') as cloud:
        result, _ = dynamics.fit(tracks,cloud['xyz_m'])
        assert result['gradient_norm'] < 1e-10
    print('COM gradient without rotation',result['gradient_norm'])
    # Repeat from anonymous observations only, in reverse row order and a
    # different world coordinate frame. Do not copy any oracle into this path.
    folder = data/'bent'
    r = Rotation.from_rotvec([.31,-.27,.64]).as_matrix()
    shift = np.array([.38,-.2,.3])
    T = np.eye(4)
    T[:3,:3],T[:3,3] = r,shift
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        a = Path(tmp)/'cloud.npz'
        with np.load(folder/'multi.npz') as cloud:
            np.savez(a,xyz_m=cloud['xyz_m'][::-1].astype(float)@r.T+shift,rgb=cloud['rgb'][::-1])
        clips = []
        for path in sorted(folder.glob('view*.npz')):
            with np.load(path) as d:
                clips.append(Path(tmp)/path.name)
                np.savez(clips[-1],V=d['V']@np.linalg.inv(T),rgb=d['rgb'],K=d['K'],t=d['t'])
        track = Path(tmp)/'track.npz'
        infer(a,clips,track)
        old = np.load(out/'track-bent-multi.npz')
        new = np.load(track)
        agree = (old['labels'] == new['labels'][::-1])
        gap = np.linalg.norm(old['poses'][:,:,:3]@r.T+shift-new['poses'][:,:,:3],axis=2)
        print('coordinate change: different labels',(~agree).sum(),'max pivot gap (m)',gap.max())
        assert agree.all() and gap.max() < .001


if __name__ == '__main__':
    check(Path(sys.argv[1]))
