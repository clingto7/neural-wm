"""Recompute paired effects and uncertainty from the fixed 6E archives."""
from pathlib import Path
import json
import sys
import numpy as np


def summarize(out):
    data = dict(np.load(out/'synthetic.npz'))
    tags = data['tags'].tolist()
    cases = data['cases'].tolist()
    scores = data['cm']
    assert scores.shape==(12,3,8,32)
    assert data['seeds'].tolist()==[15000,15001,15002]
    assert all(np.isfinite(v).all() for v in data.values() if v.dtype.kind=='f')
    np.testing.assert_allclose(scores,data['by_action'].mean(-1))
    np.testing.assert_allclose(scores[0,:,:3],0.,atol=1.e-7)
    np.testing.assert_array_equal(data['delta'][0],0.)
    np.testing.assert_array_equal(data['delta'][2],0.)
    picks = {k[5:]:v for k,v in data.items() if k.startswith('pick_')}
    for k,v in picks.items():
        if k in tags:
            assert (v==tags.index(k)).all()
        else:
            np.testing.assert_array_equal(v[0],data['cost_'+k].argmin(0))
    # Offline reference only. The best replay can differ for each world/corruption.
    picks['oracle'] = scores.argmin(0,keepdims=True)
    stats,errors,masses = {},{},{}
    for k,idx in picks.items():
        def gather(x):
            return np.take_along_axis(data[x],idx,axis=0)[0]
        e = errors[k] = gather('cm')
        mass = masses[k] = gather('grams')
        accepted = np.linalg.norm(data['delta'],axis=-1)>1.e-9
        edited = np.take_along_axis(accepted,idx,axis=0)[0]
        stats[k] = dict(cm=e.mean(),grams=mass.mean(),rgb_rmse=gather('rgb').mean(),
                        worse_1cm_pct=100*np.mean(e>scores[0]+1.),
                        correct_physics_drift_cm=e[:,:3].mean(),
                        correct_mass_drift_5g_pct=100*np.mean(mass[:,:3]>5),
                        physics_update_pct=dict(zip(cases,100*edited.mean((0,2)))),
                        mass_by_case_g=dict(zip(cases,mass.mean((0,2)))),
                        by_case=dict(zip(cases,e.mean((0,2)))),
                        choices=dict(zip(tags,np.bincount(idx.ravel(),minlength=len(tags)).tolist())))
        print(k,'cm g rgb drift_cm >1cm_pct',*[round(stats[k][f],4) for f in
              ['cm','grams','rgb_rmse','correct_physics_drift_cm','worse_1cm_pct']])
    # Resample whole anchors, keeping all 8 perturbations and all 3 actions paired.
    rng = np.random.default_rng(42)
    boot = rng.integers(96,size=(5000,96))
    comparisons = {}
    for a,b in [('A','P1V1'),('B','P1V1'),('B','A'),('B_view','B'),
                ('suffix','A'),('B','suffix'),('B','oracle'),('B','A_full'),
                ('B_fit','A'),('B_suffix','suffix'),('B_turn','B'),
                ('B_reset','B'),('B_view','B_reset'),('B_view','B_turn')]:
        diff = (errors[a]-errors[b]).mean(1).ravel()
        ci = np.quantile(diff[boot].mean(1),[.025,.975])
        dg = (masses[a]-masses[b]).mean(1).ravel()
        comparisons[a+' minus '+b] = dict(cm=diff.mean(),ci95=ci.tolist(),grams=dg.mean(),
            grams_ci95=np.quantile(dg[boot].mean(1),[.025,.975]).tolist())
        print(a,b,round(diff.mean(),5),ci.round(5))
    result = dict(summary=stats,paired=comparisons)
    (out/'synthetic.json').write_text(json.dumps(result,indent=2,allow_nan=False))


def archive_check(root,out):
    info,held = [json.loads((out/f'{key}.json').read_text()) for key in ('choices','held')]
    images = json.loads((root/'wide/results.json').read_text())
    for key in ('A','B'):
        row = info[key]
        for tag,d in row['metrics'].items():
            np.testing.assert_allclose(d['mae'],images[row['shot']][tag]['whole_mae'])
        for metric,chosen in row['selected'].items():
            assert chosen==min(row['metrics'],key=lambda t:row['metrics'][t][metric])
        assert row['subset_pick']==min(row['subset_px'],key=row['subset_px'].get)
    assert info['sensitivity']['AB']['rms_px'][4]<1.e-8
    for tag,p in info['subset'].items():
        assert p[-1]==info['archive']['J'][-1]
        for i,bit in enumerate(tag):
            assert p[i]==info['archive']['JK'[int(bit)]][i]
    with np.load(out/'held.npz') as data:
        assert data['actions'].tolist()==list(held['actions'])
        assert data['target'].shape==(40,31,7)
        e = 100*np.sqrt(((data['prediction'][...,:3]-data['target'][None,...,:3])**2).sum(-1).mean(-1))
        np.testing.assert_allclose(e,data['cm'])
        assert np.isfinite(data['vel']).all() and np.isfinite(data['deg']).all()
        for tag,value in zip(data['tags'],e):
            np.testing.assert_allclose(value.mean(),held['summary'][tag]['cm'])
        tags = data['tags'].tolist()
        for a,b in [('P','S'),('J','0000'),('K','1111')]:
            np.testing.assert_allclose(e[tags.index(a)],e[tags.index(b)],atol=1.e-7)
    print('Verified 5D frame scores, subset membership, 40 held actions and archived controls.')

    # Count sign agreement within the same 8 paired contrasts per coordinate.
    # A and B have only 2D motion proxies for the hybrid states, never RGB renders.
    contrasts = {}
    for i,name in enumerate(info['order'][:4]):
        pairs = [(k,k[:i]+'1'+k[i+1:]) for k in info['subset'] if k[i]=='0']
        actual = np.array([held['summary'][b]['cm']-held['summary'][a]['cm'] for a,b in pairs])
        np.testing.assert_allclose(actual.mean(),held['effects'][name]['mean_cm'])
        row = dict(delta_cm=actual.tolist())
        for label in ('A','B'):
            r = info[label]['subset_px']
            diff = np.array([r[b]-r[a] for a,b in pairs])
            row[label] = dict(delta_px=diff.tolist(),agree=int((diff*actual>0).sum()))
        contrasts[name] = row
        print(name,'A/B signs matching C out of 8',row['A']['agree'],row['B']['agree'])
    (out/'contrasts.json').write_text(json.dumps(contrasts,indent=2,allow_nan=False))


if __name__=='__main__':
    root,out = map(Path,sys.argv[1:])
    archive_check(root,out)
    summarize(out)
