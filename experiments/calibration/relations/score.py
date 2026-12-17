"""Eval-only labels, rigid reference transforms and secondary camera."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist
import torch
from evaluate import reference,rmse
from evidence import SCENES,folder,scene,Scene
from motion import FRAMES
from group import MODES
from fresh import FRESH
from order import DEV
from appearance import refine


def partition(ids,labels):
    m,n = int(ids.max()),int(labels.max())
    counts = np.bincount(ids*(n+1)+labels,minlength=(m+1)*(n+1)).reshape(m+1,n+1)
    overlap = counts[1:,1:]
    union = counts[1:].sum(1,keepdims=True)+counts[:,1:].sum(0)-overlap
    mat = overlap/union
    rows,cols = linear_sum_assignment(-mat)
    return dict(iou=float(mat[rows,cols].sum()/max(m,n,1)),groups=m,
                matched=counts.tolist(),fp=int(counts[1:,0].sum()),miss=int(counts[0,1:].sum()))


def distortion(x,dx,labels):
    errs = []
    for i in range(1,int(labels.max())+1):
        ids = labels==i
        errs.extend((pdist((x+dx)[ids])-pdist(x[ids]))**2)
    return 100*float(np.sqrt(np.mean(errs)))


def assess(src,root,kind,methods):
    train = scene(src)
    other = Scene(src/'multi.npz',src/'view1.npz')
    if kind in ('static','fresh','early','relative'):
        refine(train)
        other.color,other.alpha,other.scale = train.color,train.alpha,train.scale
        other.zero = other.render(other.x)
    gt,labels = reference(src,train.keep,FRAMES+[18,24])
    moving = labels>0
    x = train.x.numpy()
    fit = len(FRAMES)
    stats = {}
    name = src.name
    for mode in methods:
        with np.load(root/kind/name/f'{mode}.npz') as data:
            np.testing.assert_array_equal(train.keep,data['keep'])
            groups,dx = data['groups'],data['dx']
            np.testing.assert_array_equal(data['frames'],FRAMES+[18,24])
        if name=='still':
            assert not groups.any() and not dx.any()
            stats[mode] = {'groups':0}
            continue
        row = partition(groups,labels)
        err = dx-gt
        row.update(initial=rmse(gt[:fit,moving]),cm=rmse(err[:fit,moving]),
                   future=rmse(err[fit:,moving]),warp=distortion(x,dx[fit-1],labels),
                   total=rmse(err[:fit])*np.sqrt(len(x)/moving.sum()))
        for key,s in [('train',train),('other',other)]:
            loss = sum(s.residual(s.x+torch.from_numpy(d),t).square().sum()
                       for d,t in zip(dx,FRAMES))
            row[key] = float(1-loss/(s.ref[FRAMES]-s.ref[0]).square().sum())
        stats[mode] = row
        print(name,mode,row['groups'],np.round([row[k] for k in
            ['iou','cm','warp','future','train','other']],3))
    return stats


if __name__ == '__main__':
    base,root = map(Path,sys.argv[1:3])
    kind = sys.argv[3] if len(sys.argv)>3 else 'rigid'
    scores = {}
    names = FRESH if kind=='fresh' else (*SCENES,'transfer')
    if kind in ('early','relative'):
        names = (*FRESH,*DEV)
    for name in names:
        methods = sorted(f.stem for f in (root/kind/name).glob('*.npz'))
        if kind=='fine' and name=='still':
            continue
        required = {'relative':{'relative'},'early':{'links','slots2'},'rigid':set(MODES),'static':{'geometry','links','slots2'},
                    'wide':{'links'},'fresh':{*MODES,'soft'},
                    'fine':{'slots2'} if name=='slide' else {'geometry','slots2','links'}}
        assert set(methods)==required[kind],(name,methods)
        src = root/'unseen'/name if name in FRESH else folder(base,root,name)
        scores[name] = assess(src,root,kind,methods)
    (root/f'{kind}.json').write_text(json.dumps(scores,indent=2,allow_nan=False))
