"""Development checks only, no held-out labels."""
from run import *
from physics import rollout,render,T

torch.set_num_threads(2)
ids,m=scene.world(4,3)
g,perm=scene.inputs(4)
acts=scene.actions()
p,d=scene.simulate(scene.X,ids,m,acts)
rgb=scene.video(p,4)
x=tensor(g[:,:3])
a=tensor(acts)
j=hit(x,a)
labels=ids[perm]
w=tensor((labels[j.numpy(),None]==labels).astype(float))
unit=tensor(m[labels[j.numpy()]])
positions=rollout(x,a,w,unit)
err=(positions-tensor(p[:,:,perm])).norm(dim=-1).max().item()
print('max point error vs MuJoCo, m',err)
assert err<.001
assert (positions[0,-1]-x).std(0).min()>.0001
# Differentiate only the structure -> moments -> motion pathway by subtraction.
z=(w*.6+.2).requires_grad_()
mass=unit.clone().requires_grad_()
def f(z,mass,detach=False):
    return (render(rollout(x,a,z,mass,detach),tensor(g[:,3:]))-tensor(rgb)).square().mean()
dw,dm=torch.autograd.grad(f(z,mass),(z,mass))
stop=torch.autograd.grad(f(z,mass,True),z)[0]
assert (dw-stop).abs().max()>1e-6
for v,grad in [(z,dw),(mass,dm)]:
    idx=np.unravel_index(grad.abs().argmax().item(),v.shape)
    delta=torch.zeros_like(v)
    delta[idx]=1e-7
    def val(h):
        return f(z+h,mass) if v is z else f(z,mass+h)
    torch.testing.assert_close((val(delta)-val(-delta))/2e-7,grad[idx],atol=1e-8,rtol=1e-5)
w1=fit(g,acts,rgb)[0]
w2=fit(g[::-1].copy(),acts,rgb)[0]
np.testing.assert_allclose(w1,w2[:,::-1],atol=1e-6)
s=partition(g,acts,w1)
assert np.array_equal(same(s),same(labels))
assert not set(j.tolist()) & set(hit(x,tensor(scene.actions(1))).tolist())
assert np.isclose(fit(g,acts[:1],rgb[:1],groups=np.arange(len(g)))[1][j[1]],M0)
print('PASS: 3D rotation, gradients, permutation, disjoint actions, unseen mass default')
