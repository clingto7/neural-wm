"""Offline checks. Saved model must only be fitted to the original calibration clips."""
import sys,json
from pathlib import Path
import numpy as np
from model import *
from experiment import evaluate,predict
root=Path(sys.argv[1])
for kind,indices in [('open',range(5,16)),('solid',range(2,4))]:
    p=root/kind
    params=json.loads((p/'model.json').read_text())
    if (p/'frozen.json').exists():
        assert params==json.loads((p/'frozen.json').read_text())
    g,v=reconstruct(p)
    np.testing.assert_array_equal(np.load(p/'splats.npz')['xyzrgb'],g)
    assert g.shape[1]==6
    original=json.loads((p/'scores.json').read_text())
    if kind=='open':
        extra=evaluate(p,g,v,params,range(10,16))
        original.update({str(i):row for i,row in extra.items()})
        (p/'extended.json').write_text(json.dumps(original,indent=2))
    for i in indices:
        f=p/str(i)
        b=np.load(f/'release.npy')
        oracle=np.load(f/'oracle.npy')
        np.testing.assert_allclose(oracle[0],b,atol=1.e-6)
        with np.load(f/'comparison.npz') as data:
            np.testing.assert_array_equal(data['reference'],np.load(f/'clip.npy')[:,1:])
            for name,m in original[str(i)].items():
                xyz=predict(params,g[::-1],b,name)
                np.testing.assert_allclose(xyz,data[name+'_xyz'])
                np.testing.assert_allclose(m['cm'],np.sqrt(((xyz-oracle[FRAMES])**2).sum(1).mean())*100)
                np.testing.assert_allclose(m['rgb_rmse'],np.sqrt(((data[name].astype(float)-data['reference'])**2).mean()))
    for subset in ([[5,6,7],list(range(10,16)),[5,6,7,*range(10,16)],[8],[9]] if kind=='open' else [[2,3]]):
        print(kind,subset)
        for name in ['solid','depth_fit','joint']:
            print(name,np.round([np.mean([original[str(i)][name][k] for i in subset]) for k in ['rgb_rmse','cm','speed']],4))
    if kind=='open':
        for i in range(10,16):
            print(i,[(key,round(original[str(i)][key]['rgb_rmse'],3),round(original[str(i)][key]['cm'],2)) for key in ['solid','depth_fit','joint']])
    # End-to-end gradient of cached photographic loss away from impact knots.
    release=np.load(p/'0/release.npy')
    lut=torch.tensor(cost(v,release,np.load(p/'0/clip.npy')).sum(0))
    def criterion(x):
        return loss(lut,float(release[2]),*x)
    x=torch.tensor([params['height']+.000173,params['bounce']+.001],dtype=torch.float64,requires_grad=True)
    grad=torch.autograd.grad(criterion(x),x)[0]
    for k in range(2):
        delta=torch.zeros_like(x)
        delta[k]=1.e-8
        torch.testing.assert_close(grad[k],(criterion(x+delta)-criterion(x-delta))/2e-8,atol=1.e-4,rtol=1.e-5)
print('PASS: full RGB, geometry and trajectory scores, shuffled order, gradients')
