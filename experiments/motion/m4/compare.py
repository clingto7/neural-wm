"""Paired comparisons clustered by initial anchor, not by perturbation."""
from pathlib import Path
import numpy as np
import sys
out = Path(sys.argv[1])
idx = np.random.default_rng(42).integers(16,size=(4000,16))
for k in (3,5):
    for action in ('low','slide'):
        d = np.load(out/f'errors{k}-{action}.npz')
        assert all(np.isfinite(v).all() and len(v)==128 for v in d.values())
        print(k,action)
        pairs = [('reverse','forward'),('mixed','keep'),('wide','mixed'),
                 ('local','mixed'),('adapted','mixed'),('mixed','quarter')]
        if k==5:
            pairs.append(('mixed','freeze_new'))
        for a,b in pairs:
            delta = (d[a]-d[b]).reshape(8,16).mean(0)
            bounds = np.quantile(delta[idx].mean(1),[.025,.975])
            print(a,b,round(delta.mean(),4),bounds.round(4))
