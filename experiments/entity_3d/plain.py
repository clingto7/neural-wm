"""Appearance control, same worlds and actions. python plain.py OUTPUT_ROOT"""
from pathlib import Path
import sys,json
import numpy as np
import torch
import scene
from physics import fit,partition
from run import same

torch.set_num_threads(2)
out=Path(sys.argv[1])/'test'
scene.COLORS[:]=[.7,.5,.3]
rows=[]
for seed in range(3100,3108):
    for k in range(1,5):
        ids,m=scene.world(seed,k)
        g,perm=scene.inputs(seed)
        act=scene.actions()
        rgb=scene.video(scene.simulate(scene.X,ids,m,act)[0],seed)
        w,_,_=fit(g,act,rgb)
        labels=partition(g,act,w)
        rows.append(dict(seed=seed,k=k,exact=bool((same(labels)==same(ids[perm])).all()),
                         count=int(labels.max()+1)))
print('plain colors exact',sum(r['exact'] for r in rows),'of',len(rows))
(out/'plain.json').write_text(json.dumps(rows,indent=2))
