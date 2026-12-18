"""6I oracle evaluation. Only use after all groups and physical choices are frozen."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment

from discover_data import sources
from score_full_clip import MASS, native, native_model, read, replay, sample, score


def match(pred,target):
    m,n = int(pred.max()),int(target.max())
    counts = np.bincount(pred.astype(int)*(n+1)+target,minlength=(m+1)*(n+1)).reshape(m+1,n+1)
    overlap = counts[1:,1:]
    union = counts[1:].sum(1,keepdims=True)+counts[:,1:].sum(0)-overlap
    mat = overlap/union
    rows,cols = linear_sum_assignment(-mat)
    return dict(groups=m,objects=n,iou=float(mat[rows,cols].sum()/max(m,n)) if n or m else 1.,
                fp=int(counts[1:,0].sum()),miss=int(counts[0,1:].sum()),matrix=counts.tolist())


def evaluate_membership(out,base,rel):
    files = sources(base,rel)
    for subdir in ('private','holdout-private'):
        files.update({p.name:p for p in (out/subdir).iterdir() if p.is_dir()})
    result = {}
    for name,src in files.items():
        split,folders = {
            'private': ('followup', ('extra','extra-base','extra-visible','extra-revisit')),
            'holdout-private': ('holdout', ('blind','blind-replay','blind-visible','blind-revisit'))
        }.get(src.parent.name, ('dev', ('discovery','proposals','supported','revisit')))
        discovery,plain,visible,revisited = [out/f for f in folders]
        asset = read(plain/'entities.json')[name]['asset']
        with np.load(src/'truth-multi.npz') as data:
            # Ray-hit owner labels are direct. Evaluate only moving identities.
            labels = data['labels'].astype(int)
            poses = data['poses']
        target = np.zeros_like(labels)
        for i,path in enumerate(poses,1):
            if np.any(path!=path[0]):
                target[labels==i] = target.max()+1
        stats = result[name] = dict(split=split,asset=asset)
        for kind in ('raw','fill'):
            with np.load(discovery/asset/f'clip-{name}-{kind}.npz') as data:
                for method in ('geometry','links','relative'):
                    stats[kind+'_'+method] = match(data[method],target)
        for method,path in [('replay',plain),('visible',visible)]:
            with np.load(path/f'{name}.npz') as data:
                stats[method] = match(data['owners'],target)
        with np.load(revisited/f'{name}.npz') as data:
            stats['rolling'] = match(data['owners'],target)
            stats['stable'] = match(data['verified'],target)
            assert np.all((data['verified']==0)|(data['owners']!=0))
        stats['offset'] = read(revisited/'entities.json')[name]['offset']
        print(name,*[(k,stats[k]['groups'],round(stats[k]['iou'],3)) for k in
                     ('fill_geometry','replay','visible','rolling','stable')])
    for split in ('dev','followup','holdout'):
        rows = [r for r in result.values() if r['split']==split]
        print(split,{k:round(float(np.mean([r[k]['iou'] for r in rows])),4)
                     for k in ('fill_geometry','raw_links','fill_links','replay','visible','rolling','stable')})
    return result


def evaluate_motion(out,prior):
    # Check that the added visibility preference did not change the execution input.
    a,b = [np.load(out/d/'impulse.npz')['owners'] for d in ('proposals','supported')]
    np.testing.assert_array_equal(a,b)
    with np.load(out/'revisit/impulse.npz') as data:
        np.testing.assert_array_equal(a,data['verified'])
    runs = {k:read(out/'physics'/f'{k}.json') for k in ('binding','center','extent')}
    runs['known'] = read(prior/'clean_J_aligned.json')
    runs['known']['proxy'] = {}
    choices = {}
    for k,r in runs.items():
        assert len(r['history'])==64
        p = r['history'][-1]['after']
        choices[k] = dict(params=p,proxy=r['proxy'],mse=r['final_mse'])
    acts = list(sample(6901))+list(sample(6902))
    rates = {}
    for hz in (960,1920):
        ref,ticks = replay([MASS,9.81],acts,hz)
        np.testing.assert_allclose(ref[::2],ref[1::2],atol=1e-9,rtol=0)
        table = rates[hz] = {}
        for name,c in choices.items():
            mass,g = c['params']
            model = native_model(mass,**c['proxy'])
            est = np.stack([native(model,g,a,hz)[0][:,:3] for a in acts])
            row = table[name] = score(est,ref,ticks,hz)
            row['batches'] = np.mean(np.reshape(row['errors'],(2,-1)),axis=1).tolist()
            print(hz,name,*(round(row[k],4) for k in ('cm','pre','post')),row['batches'])
    return dict(choices=choices,actions=acts,rates=rates)


def main(out,base,rel,prior):
    groups = evaluate_membership(out,base,rel)
    body = evaluate_motion(out,prior)
    (out/'scores.json').write_text(json.dumps(dict(groups=groups,body=body),indent=2,allow_nan=False))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
