"""One horizontal row suffices for a uniform orthographic strip on a rail.
Length in m, time in s, mass in kg. Only initial splats, RGB and actions enter fit.
"""
import torch
import numpy as np

PITCH = .004
X = (np.arange(200)-99.5)*PITCH
T = np.arange(16)*.04
G = 9.81
SIGMA = .8*PITCH
DEFAULT = (.50,.28,0.)  # total mass, effective Coulomb friction, seam
MARGIN = 2.e-5  # minimum normalized RGB MSE advantage to commit a topology


def initialize(splats):
    # Uniform Gaussian lattice, shuffled, no instance column.
    z = splats[:,:,2]
    elevated = z>np.median(z,axis=1,keepdims=True)+.015
    x = splats[:,:,0]
    lo = np.where(elevated,x,np.inf).min(1)-PITCH/2
    hi = np.where(elevated,x,-np.inf).max(1)+PITCH/2
    colors = [np.stack([g[m,3:6].mean(0) for g,m in zip(splats,mask)])
              for mask in [~elevated,elevated]]
    return tuple(torch.as_tensor(p,dtype=torch.float64) for p in (lo,hi,*colors))


def solve(params,edges,actions,split,times=T,detach_mass=False):
    """Exact 1D impulse projection for initially touching zero-restitution bodies.
    Equal density and friction. If closing, conserve momentum and enforce v1=v2.
    Otherwise contact impulse is zero. Integrate kinetic friction to rest.
    """
    lo,hi = edges[:2]
    m,mu,c = params.unbind(-1)
    point,J = torch.as_tensor(actions,dtype=m.dtype).T
    assert ((point>lo[:,None]) & (point<hi[:,None])).all()
    f = (c-lo)/(hi-lo)
    if detach_mass:
        f = f.detach()
    hit_left = point<c[:,None]
    impulse = J[None,:,None]
    if split:
        closing = (hit_left & (J>0)) | (~hit_left & (J<0))
        v_free = torch.stack((hit_left/f[:,None],(~hit_left)/(1-f[:,None])),-1)
        gain = torch.where(closing[:,:,None],1.,v_free)
    else:
        gain = torch.ones((len(m),len(J),2),dtype=m.dtype)
    v = impulse*gain/m[:,None,None]
    acc = mu[:,None,None,None]*G
    duration = torch.minimum(torch.as_tensor(times,dtype=m.dtype)[None,None,:,None],
                             v.abs()[:,:,None,:]/acc)
    return duration*(v[:,:,None,:]-.5*acc*v.sign()[:,:,None,:]*duration)


def render(params,edges,disp,detach_seam=False):
    # Analytic convolution of occupied intervals with a Gaussian pixel filter.
    lo,hi,bg,fg = edges
    c = params[:,2].detach() if detach_seam else params[:,2]
    left,right = disp.unbind(-1)
    x = torch.as_tensor(X,dtype=disp.dtype)
    def edge(origin,shift):
        d = x-(origin[:,None,None]+shift)[...,None]
        return .5*torch.erf(d/(2**.5*SIGMA))
    return edge(lo,left)-edge(c,left)+edge(c,right)-edge(hi,right)


def objective(params,edges,actions,video,split,mode='joint'):
    disp = solve(params,edges,actions,split,detach_mass=mode=='visual')
    alpha = render(params,edges,disp,detach_seam=mode=='physical')
    # Exact RGB MSE, expanded along the single color direction to save memory.
    bg,fg = edges[2:]
    color = (fg-bg)[:,None,None,None,:]
    diff = video-bg[:,None,None,None,:]
    return (alpha.square()*color.square().mean(-1)-2*alpha*(diff*color).mean(-1)
            +diff.square().mean(-1)).mean((1,2,3))


def fit(edges,actions,video,split,mode='joint',start=None,steps=85):
    n = len(video)
    if start is None:
        start = torch.tensor(DEFAULT,dtype=torch.float64).repeat(n,1)
    # Optimize normalized coordinates. A cut is restricted to the middle 60%.
    lo,hi = edges[:2]
    scale = torch.stack((torch.full_like(lo,.12),torch.full_like(lo,.085),.15*(hi-lo)),1)
    free = torch.tensor([mode!='structure',mode!='structure',split],dtype=torch.float64)
    x = torch.zeros_like(start,requires_grad=True)
    opt = torch.optim.Adam([x],lr=.095)
    for i in range(steps+1):
        params = start+x*scale*free
        loss = objective(params,edges,actions,video,split,mode)
        if i==steps:
            break
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
        with torch.no_grad():
            limits = torch.stack((lo+.2*(hi-lo),hi-.2*(hi-lo)),1)
            p = start+x*scale
            p[:,0].clamp_(.22,.85)
            p[:,1].clamp_(.08,.55)
            p[:,2] = p[:,2].clamp(limits[:,0],limits[:,1])
            x.copy_((p-start)/scale)
    return params.detach(),loss.detach()


def choose(one,two):
    # No gradients through a discrete topology switch. Ties leave the initial
    # one-body prediction in place while retaining both fits for the next update.
    gap = one[1]-two[1]
    split = gap>MARGIN
    return torch.where(split[:,None],two[0],one[0]),split,gap
