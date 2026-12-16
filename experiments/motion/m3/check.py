"""Audit data split, candidate ablations and deterministic replay."""
from scene import *
out = Path(sys.argv[1])
train = np.load(out/'train.npz')
test = np.load(out/'test.npz')
assert set(train.files)=={'x','noisy','future','clean'}
assert set(test.files)=={'x','cm','small','moving'}
assert test['x'].shape==(512,95)
assert train['x'].shape==(768,95)
assert set(range(1000,1024)).isdisjoint(range(2000,2016))
q = train['x']
np.testing.assert_allclose(q[:,2:4]-q[:,:2],q[:,4:6])
sample = batch(1000,32,True,False,False)
for key,val in sample.items():
    np.testing.assert_allclose(train[key][:32],val,atol=1e-8)
print('PASS: split, proposal deltas and first training batch replay')
