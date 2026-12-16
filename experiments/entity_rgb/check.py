import torch
import numpy as np
from experiment import observe,fit,learn,PITCH,SHAPE,infer,project

torch.set_num_threads(1)
for seed in range(41,45):
    g,rgb,offsets,_ = observe(seed,False,20,0)
    other,whole,cmd,_ = observe(seed,True,20,0)
    assert np.array_equal(g,other) and np.array_equal(offsets,cmd)
    assert np.array_equal(rgb[0],whole[0]) and not np.array_equal(rgb[-1],whole[-1])
    floor,snaps,p,history,_ = fit(g,rgb,offsets)
    perm = np.random.default_rng(seed).permutation(len(g))
    _,_,q,_,_ = fit(g[perm],rgb,offsets)
    np.testing.assert_allclose(p[perm],q,atol=1e-5)
    assert history[-1]<history[0] and len(snaps['rgb'][0])==2
    assert len(fit(other,whole,cmd)[1]['rgb'][0])==1
    # Same command but frozen RGB: a motion command alone cannot identify the target.
    # A pure vertical command is a separate exact null direction of the renderer.
    vertical = offsets.copy()
    vertical[:,1] = 0
    q,h = learn(g,PITCH,floor,rgb,vertical)
    assert np.all(q[g[:,2]>floor+.015]==.5) and h[0]==h[-1]
    q,h = learn(g,PITCH,floor,np.repeat(rgb[:1],len(rgb),axis=0),offsets)
    assert np.mean(q[g[:,2]>floor+.015])<.2
print('PASS: identical initial input, RGB counterfactual, permutation, vertical null, frozen video')
