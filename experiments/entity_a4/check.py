"""Recompute saved errors and test the height-radius ambiguity."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from bounce import tensor,dynamics,TEST,R,TRAIN,FRAMES,image
root=Path(sys.argv[1])
z=np.load(root/'test/contact.npz')
data=json.loads((root/'test/contact.json').read_text())
for name,q in data.items():
    if name=='truth':
        continue
    params=tensor(q['params'])
    xyz,impacts=dynamics(params,TEST,np.arange(1,26))
    np.testing.assert_allclose(xyz,z[name])
    errs=100*np.sqrt(((z[name]-z['ref'])**2).sum(-1).mean(2))
    np.testing.assert_allclose(errs,q['cm'])
    print(name,'cm',errs.mean(), 'max',errs.max(),'MAE',abs(params.numpy()-z['truth']).mean(0))
    fourth=impacts[:,:,2]+(impacts[:,:,2]-impacts[:,:,1])*params[:,3,None]
    print('earliest fourth',fourth.min().item())
p=tensor(z['truth']).requires_grad_()
changed=p.detach().clone()
changed[:,0]-=.005*torch.sqrt(1+changed[:,1:3].square().sum(1))
f=lambda x:dynamics(x,TRAIN,FRAMES)[0]
torch.testing.assert_close(f(p),dynamics(changed,TRAIN,FRAMES,R+.005)[0])
loss=lambda x: (image(f(x))**2).sum()
grad=torch.autograd.grad(loss(p),p)[0]
for j in range(5):
    eps=torch.zeros_like(p)
    eps[0,j]=1e-7
    torch.testing.assert_close(grad[0,j],(loss(p+eps)-loss(p-eps))/2e-7,atol=1e-5,rtol=1e-4)
print('PASS: identical trajectories with +5 mm radius and shifted plane, gradients and scores')
for path in sorted(root.glob('iter*.json')):
    rows=json.loads(path.read_text())
    def match(a,b):
        return np.array_equal(np.equal.outer(a,a),np.equal.outer(b,b))
    for r in rows:
        assert np.all(np.diff(r['history'])<0)
        for k in ['old','refit','revision']:
            assert r[k]['exact']==match(r[k]['labels'],r['truth'])
    print(path.name,len(rows),'worlds, first pass correct',sum(match(r['first'],r['truth']) for r in rows))
    for k in ['old','refit','revision']:
        print(k,sum(r[k]['exact'] for r in rows),np.mean([r[k]['late'] for r in rows]))
