"""Exploratory repair: register a planar T against the first frame only."""
import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn.functional as F
from visual import observed


def refine(clip, pose, render):
    ref = observed(clip.rgb[:1])
    angle = 2*np.arctan2(pose[6], pose[3])
    def state(x):
        a = (angle+x[2]*.04)/2
        return torch.stack((pose[0]+x[0]*.003, pose[1]+x[1]*.003,
                            x.new_tensor(pose[2]), a.cos(), x.new_zeros(()),
                            x.new_zeros(()), a.sin()))
    def objective(x):
        t = torch.tensor(x, device="cuda", dtype=torch.float32, requires_grad=True)
        diff = (render(state(t)[None])-ref)[:, None]
        loss = 100*sum(F.avg_pool2d(diff, k).square().mean() for k in (1, 4, 8))
        g, = torch.autograd.grad(loss, t)
        return loss.item(), g.detach().cpu().double().numpy()
    result = minimize(objective, np.zeros(3), jac=True, method="L-BFGS-B",
                      bounds=[(-4, 4)]*3, options={"maxiter": 20})
    if not np.isfinite(result.fun) or result.fun >= objective(np.zeros(3))[0]:
        return pose
    return state(torch.tensor(result.x)).numpy()
