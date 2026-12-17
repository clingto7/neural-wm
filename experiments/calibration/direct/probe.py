"""Numerical derivative checks. No reference trajectories used for optimization."""
from dynamics import solver, DEFAULT
from render import Scene
import torch
import numpy as np


def probe():
    run = solver()
    for kind in ('impulse_N_s','velocity_m_s'):
        act = dict(kind=kind, vector=[.22,0,0])
        q,j = run(DEFAULT,act)
        print(kind, 'free flight derivative norms', np.linalg.norm(j[:14],axis=(0,1)))
        for k in range(2):
            eps = np.eye(2)[k]*1e-6
            a = run(DEFAULT+eps,act)[0]
            b = run(DEFAULT-eps,act)[0]
            np.testing.assert_allclose((a-b)[:14]/2e-6,j[:14,:,k],atol=1e-7)
    s = Scene.__new__(Scene)
    s.V = torch.eye(4)
    s.h,s.w = 6,8
    s.K = torch.tensor([[5.,0.,4.],[0.,5.,3.]])
    s.clear = torch.tensor([.7,.3,.2])
    s.scale = torch.tensor([[.23],[.25],[.38]],requires_grad=True)
    s.alpha = torch.tensor([[.71],[.36],[.57]],requires_grad=True)
    x = torch.tensor([[-.1,.05,1.],[.08,.12,1.2],[.02,-.18,1.4]],requires_grad=True)
    c = torch.tensor([[.9,.2,.3],[.6,.6,.7],[.3,.8,.2]],requires_grad=True)

    def test(x,c,scale,alpha):
        s.scale,s.alpha = scale,alpha
        return s.render(x,c)
    assert torch.autograd.gradcheck(test,(x,c,s.scale,s.alpha))
    print('CPU splat XYZ/RGB/scale/opacity and MJX mass/gravity checks passed')


if __name__ == '__main__':
    probe()
