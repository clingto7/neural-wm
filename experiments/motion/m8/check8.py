"""Columns are mean per-object trajectory RMSE (cm), RGB RMSE (0-255), active rate."""
import sys
import numpy as np
from pathlib import Path

a = np.load(Path(sys.argv[1])/'scores.npz')
for k in a.files:
    assert a[k].shape==(96,3) and np.isfinite(a[k]).all()
    prefix,policy=k.split('_',1)
    if prefix.endswith('alt'):
        np.testing.assert_array_equal(a[k][:,[0,2]],a[k.replace('alt','')][:,[0,2]])
    if policy in ('first','current','locked','rollback','reversible'):
        np.testing.assert_array_equal(a[k][:,0],a[prefix+'_mask'][:,0])
    if policy=='reversible' and len(prefix)==1:
        assert not a[k][:,2].any()
    if policy=='locked' and len(prefix)==3:
        assert (a[k][:,2]>=a[prefix[:2]+'_locked'][:,2]).all()
    if policy in ('mask','robust','rule','rule_add','current','reversible','locked'):
        print(k,*a[k].mean(0).round(4))
rng = np.random.default_rng(8)
idx = rng.integers(96,size=(10000,96))
for baseline in ['robust','rule']:
    diff = a['111_mask'][:,0]-a['111_'+baseline][:,0]
    print('stable mask minus',baseline,'cm',diff.mean(),np.quantile(diff[idx].mean(1),[.025,.975]),
          'wins',sum(diff<0))
for i in [0,1]:
    print('C misregistered',i,'known false positives',a['000_current'][i::2,2].sum(),
          'stable cm',a['111_mask'][i::2,0].mean())
