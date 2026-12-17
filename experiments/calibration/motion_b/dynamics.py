"""B3 diagnostic: propagate a dynamics residual to soft membership through COM.
Only one externally excited motion group is supported in this diagnostic.
"""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)


def read(folder, track):
    action = json.loads((folder/'action.json').read_text())
    if action['split'] != 'train':
        raise ValueError('Expected training action')
    with np.load(track) as d:
        if d['poses'].shape[1] != 1:
            raise ValueError('Action to entity correspondence is ambiguous')
        p = d['poses'][:,0]
        rot = Rotation.from_rotvec(p[:,3:]).as_matrix()
        return (action, torch.tensor(d['t']), torch.tensor(p[:,:3]),
                torch.tensor(rot), d['motion_support'], d['initial'])


def design(clips):
    # x(t)-x(0) = v0*t + g*t²/2 + sum_j max(t-t_j,0)*dv_j
    # Fit unrestricted g, inverse mass and sparse changes in velocity. No
    # timing or direction of contacts enters the fit. Deviations are nuisance
    # parameters and must not be replayed as contacts in a new action.
    n = len(clips[0][1])
    blocks, known = [], []
    for i,(action,t,*_) in enumerate(clips):
        vector = torch.tensor(action['vector'])
        fixed = action['kind']=='velocity_m_s'
        b = torch.zeros(n,3,4+3*(n-2)*len(clips))
        b[:,:,:3] = t[:,None,None].square()*.5*torch.eye(3)
        if action['kind'] not in ('velocity_m_s','impulse_N_s'):
            raise ValueError('unknown action')
        if not fixed:
            b[:,:,3] = t[:,None]*vector
        known.append(t[:,None]*vector if fixed else torch.zeros(n,3))
        offset = 4+3*(n-2)*i
        jumps = (t[:,None]-t[None,1:-1]).clamp_min(0.)
        b[:,:,offset:offset+3*(n-2)] = torch.kron(jumps,torch.eye(3)).reshape(n,3,-1)
        blocks.append(b.flatten(0,1))
    return torch.cat(blocks), torch.cat(known).flatten()


def solve(A, y):
    # Iteratively reweighted least squares for a smoothed group-L1 penalty.
    gram, rhs = A.T@A, A.T@y
    weight = torch.ones((A.shape[1]-4)//3)
    for _ in range(24):
        diag = torch.cat((torch.full((4,),1e-10), .00003*weight.repeat_interleave(3)))
        beta = torch.linalg.solve(gram + torch.diag(diag),rhs)
        jumps = beta[4:].reshape(-1,3)
        weight = (jumps.square().sum(1)+1.e-6).rsqrt()
    return beta, jumps


def fit(clips, xyz):
    A, v = design(clips)
    candidates = np.logical_or.reduce([d[5]>0 for d in clips])
    coords = torch.tensor(xyz[candidates], dtype=torch.float64)
    prior = torch.tensor(np.mean([d[4][candidates] for d in clips],axis=0)).clamp(.05,.95)
    def displacement(com):
        return torch.cat([p-p[0]+(r-torch.eye(3))@(com-p[0])
                          for _,_,p,r,*_ in clips]).flatten()
    def objective(com):
        y = displacement(com)-v
        # Envelope gradient: hold the solution fixed in the outer residual.
        beta,jumps = solve(A,y.detach())
        if beta[3] <= 0:
            raise ValueError("Nonpositive inverse mass")
        residual = A@beta-y
        loss = .5*residual.square().sum()+.00003*(jumps.square().sum(1)+1.e-6).sqrt().sum()
        return loss, dict(g=beta[:3].tolist(), mass=float(1/beta[3]), com=com.detach().tolist(),
                          rms_cm=float(residual.detach().reshape(-1,3).square().sum(1).mean().sqrt()*100),
                          jumps=jumps.reshape(len(clips),-1,3).norm(dim=2).tolist())
    logits = torch.logit(prior).requires_grad_()
    opt = torch.optim.Adam([logits],lr=.12)
    initial = None
    for step in range(61):
        opt.zero_grad()
        w = logits.sigmoid()
        residual, params = objective((w @ coords)/w.sum())
        (1e5*residual+10*(logits.sigmoid()-prior).square().mean()).backward()
        if initial is None:
            initial = params
            sensitivity = float(logits.grad.norm())
        if step < 60:
            opt.step()
    prob = logits.sigmoid().detach().numpy()
    # Alternative explanation: a visual sample barycenter need not be the
    # physical COM. Keep membership frozen; fit an independent local offset.
    offset = torch.zeros(3,requires_grad=True)
    opt = torch.optim.Adam([offset],lr=.002)
    for step in range(61):
        opt.zero_grad()
        residual, shifted = objective(prior@coords/prior.sum()+offset)
        (1e5*residual+10*offset.square().sum()).backward()
        if step < 60:
            opt.step()
    out = dict(fixed=initial, revised=params, shifted=shifted, gradient_norm=sensitivity,
               mean_change=float(np.mean(abs(prob-prior.numpy()))))
    return out, dict(ids=np.flatnonzero(candidates), prior=prior.numpy(), weights=prob)


def main(root, output, mode):
    clips = []
    for name in ('velocity','impulse'):
        clips.append(read(root/name,output/f'track-{name}-{mode}.npz'))
        with np.load(root/name/('multi.npz' if mode=='onecam' else f'{mode}.npz')) as data:
            if len(clips)==1:
                xyz = data['xyz_m']
            else:
                np.testing.assert_array_equal(xyz, data['xyz_m'])
    result, weights = fit(clips,xyz)
    (output/f'belief-{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    np.savez(output/f'membership-{mode}.npz',**weights)
    for key in ('fixed','revised','shifted'):
        p = result[key]
        print(mode,key,p['g'],p['mass'],p['rms_cm'],np.argmax(p['jumps'],axis=1)+1)


if __name__ == '__main__':
    for mode in ('mono','multi','onecam'):
        main(Path(sys.argv[1]),Path(sys.argv[2]),mode)
