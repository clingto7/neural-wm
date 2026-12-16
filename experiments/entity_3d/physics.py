"""A3. Input columns are world xyz in m, then linear RGB. Identical solid spheres."""
import torch
import numpy as np
from scipy.sparse.csgraph import connected_components

R = .018
M0 = .032
CENTER = np.array([0.,0.,.24])
T = np.arange(1,6)*.02
S = 32
PIXEL = .012
SIGMA = .012
CAM = np.array([[1.,-2.,1.],[-2.,-.8,.7],[.3,.5,2.]])
CAM /= np.linalg.norm(CAM,axis=1,keepdims=True)
U = np.cross(CAM,[0,0,1.])
U /= np.linalg.norm(U,axis=1,keepdims=True)
AXES = np.stack((U,np.cross(CAM,U)),axis=1)


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float64)


def render(p,rgb):
    # Three calibrated orthographic views. Separable, additive Gaussian splats.
    uv = torch.einsum('...ni,vdi->...vnd',p-tensor(CENTER),tensor(AXES))
    grid = (torch.arange(S,dtype=p.dtype)-(S-1)/2)*PIXEL
    a,b = torch.exp(-.5*((uv[...,None]-grid)/SIGMA)**2).unbind(-2)
    return 1-torch.exp(-torch.einsum('...nh,...nw,nc->...hwc',b,a,rgb))


def skew(x):
    a,b,c = x.unbind(-1)
    z = torch.zeros_like(a)
    return torch.stack([z,-c,b,c,z,-a,-b,a,z],-1).reshape(*x.shape[:-1],3,3)


def rollout(x,actions,weights,unit,detach=False):
    # Each row of weights selects the rigid aggregate responding to that impulse.
    # Soft memberships relax the fit only. Recompute aggregate moments in each pass.
    w = weights.detach() if detach else weights
    total = w.sum(1,keepdim=True)
    com = w@x/total
    r = x-com[:,None]
    I = torch.eye(3,dtype=x.dtype)
    inertia = ((w*(r.square().sum(-1)+.4*R*R)).sum(1)[:,None,None]*I
               -r.transpose(1,2)@(w[:,:,None]*r))*unit[:,None,None]
    J = actions[:,3:]
    v = J/(total*unit[:,None])
    L = torch.linalg.cross(actions[:,:3]-com,J)
    inv = torch.linalg.inv(inertia)
    rot = I.expand(len(w),3,3)
    path = []
    # Torque-free body with constant world angular momentum, midpoint Lie steps.
    def omega(Q):
        return (Q@inv@Q.transpose(1,2)@L[:,:,None]).squeeze(-1)
    def advance(Q,angle):
        K = skew(angle)
        h = angle.norm(dim=-1)[:,None,None]
        return (I+torch.sinc(h/torch.pi)*K+.5*torch.sinc(h/(2*torch.pi))**2*(K@K))@Q
    for t in T:
        mid = advance(rot,.01*omega(rot))
        rot = advance(rot,.02*omega(mid))
        delta = r@(rot-I).transpose(1,2)+v[:,None]*float(t)
        path.append(x+weights[:,:,None]*delta+tensor([0,0,-4.905*t*t]))
    return torch.stack(path,1)


def hit(x,actions):
    d = torch.cdist(actions[:,:3],x)
    assert (d.min(1).values<R).all()
    return d.argmin(1)


def fit(g,actions,video,steps=65,groups=None,free_mass=True,detach=False):
    x,rgb = tensor(g[:,:3]),tensor(g[:,3:])
    a,y = tensor(actions),tensor(video)
    index = hit(x,a)
    seed = torch.nn.functional.one_hot(index,len(x)).bool()
    logits = torch.zeros(seed.shape,dtype=x.dtype,requires_grad=True)
    if groups is None:
        mapping = torch.arange(len(a))
    else:
        labels = torch.tensor(groups,dtype=torch.long)
        mapping = labels[index]
        fixed = (mapping[:,None]==labels).double()
    rho = torch.zeros(len(a) if groups is None else int(labels.max())+1,dtype=x.dtype,requires_grad=True)
    opt = torch.optim.Adam([dict(params=[logits],lr=.19),dict(params=[rho],lr=.045)])
    losses = []
    for i in range(steps+1):
        w = torch.where(seed,1.,logits.sigmoid()) if groups is None else fixed
        masses = M0*(rho*(1 if free_mass else 0)).exp()
        p = rollout(x,a,w,masses[mapping],detach)
        loss = (render(p,rgb)-y).square().mean()
        if i in (0,steps):
            losses.append(loss.item())
        if i==steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            rho.clamp_(-.85,.85)
    return w.detach().numpy(),masses.detach().numpy(),losses


def partition(g,actions,w):
    # Co-membership constrained by a common motion signature. No K or cut supplied.
    ids = hit(tensor(g[:,:3]),tensor(actions)).numpy()
    yes = w>.5
    # Link nearest surface neighbors that responded to the same set of impulses.
    dist = np.linalg.norm(g[:,None,:3]-g[None,:,:3],axis=-1)
    near = dist<1.15*np.median(np.sort(dist,axis=1)[:,1])
    same = (yes[:,:,None]==yes[:,None,:]).all(0)
    return connected_components(near&same,directed=False)[1]
