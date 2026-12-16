"""Gradient, isolation and momentum tests. Finite differences are checks only."""
from run import *
from model import objective
torch.set_num_threads(2)
private = oracle.worlds(31,4)
g,video = oracle.observe(private,ACTIONS,'rail')
e = initialize(g)
for a,b in zip(e,initialize(g[:,::-1])):
    torch.testing.assert_close(a,b)
assert np.array_equal(g[0::2],g[1::2])
p = torch.tensor([[.46,.24,.011]]*8,dtype=torch.float64,requires_grad=True)
v = torch.tensor(video)
def value(x,mode='joint'):
    return objective(x,e,ACTIONS,v,True,mode).sum()
def grad(mode):
    return torch.autograd.grad(value(p,mode),p)[0]
full = grad('joint')
physical = grad('physical')
visual = grad('visual')
torch.testing.assert_close(full[:,2],physical[:,2]+visual[:,2])
assert physical[:,2].abs().mean()>.001
for k in range(3):
    delta = torch.zeros_like(p)
    delta[:,k] = 1.e-7
    fd = (value(p+delta)-value(p-delta))/2.e-7
    torch.testing.assert_close(full[:,k].sum(),fd,atol=1.e-6,rtol=1.e-5)
print('absolute seam gradient (physical, visual)',float(physical[:,2].abs().mean()),float(visual[:,2].abs().mean()))
tog = solve(p,e,ACTIONS[:1],True)
torch.testing.assert_close(tog,solve(p,e,ACTIONS[:1],False))
assert (solve(p,e,ACTIONS,True).diff(dim=-1)>=0).all()
assert solve(p,e,[(0.,0.)],True).abs().max()==0
# The cut determines which body receives a near-seam action.
assert solve(p,e,[(.005,-.05)],True)[0,0,-1,1]==0
assert solve(p,e,[(.015,-.05)],True)[0,0,-1,1]<0
print('PASS: identical initial splats, permutation, gradient check, compression, separation, zero drift and hit routing')
