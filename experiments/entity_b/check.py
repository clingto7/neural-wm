"""Protocol checks, including a counterfactual pair with identical initial RGB-D."""
import numpy as np
from trial import capture,run_case,SHAPE,PITCH
from estimate import infer,reconstruct,project

for seed in range(10,18):
    (rgb,z,current),_ = capture(seed,0,False,0,.06)
    (rgb2,z2,current2),_ = capture(seed,0,True,0,.06)
    assert np.array_equal(rgb,rgb2) and np.array_equal(z,z2)
    assert not np.array_equal(current,current2)
    for noise in (0,.002):
        (rgb,z,current),_ = capture(seed,0,False,noise,.06)
        def snapshot(key):
            g = reconstruct(rgb,z,PITCH,key)
            floor,boxes,owner,flags = infer(g,SHAPE,PITCH,current)
            ids = np.full(SHAPE,-1)
            ids[project(g,SHAPE,PITCH)] = owner
            return floor,boxes,ids,flags
        for a,b in zip(snapshot(3),snapshot(99)):
            np.testing.assert_array_equal(a,b)
    for gap,joined,lift,counts in [(0,False,.06,[1,2]),(0,True,.06,[1,1]),
                                   (.024,False,.06,[2,2]),(0,False,.008,[1,1])]:
        rows = run_case(seed,(gap,joined,0,lift),None,False)
        assert [r['count'] for r in rows[:2]] == counts
        if counts[0]==counts[1]:
            assert rows[0]['cm']==rows[1]['cm']
        assert np.isfinite(rows[1]['cm']).all()
print('PASS: identical RGB-D pairs, shuffled inputs, split and no-change controls, finite rollouts')
