"""M2 v1: horizontal scanline through two discs on separate planes (B in front).
80 samples across 384 px, 200 px/m. Frames 0,2,...,30 at 30 Hz, RGB [0,1].
Each row is a new world. Inputs are current estimate, measured RGB, known
initial centers and speed. No masks or trajectories given to the estimator.
"""
import torch as t

X = (t.arange(80)+.5)*4.8
TIME = t.arange(16)/15
SCALE = t.tensor([.04,5.,.25,.25,.25])
LOW = t.tensor([.005,8.,.04,.04,.04])
HIGH = t.tensor([.155,27.,.96,.96,.96])
NAMES = ['keep','rgb','split','robust']
GROUPS = ['friction','radius','color']


def centers(p,start,v):
    mu = p[...,0,None]
    dt = t.minimum(TIME,v[:,None,None]/(9.81*mu))
    return start[...,None]+t.tensor([200.,-200.])[None,:,None]*(
        v[:,None,None]*dt-4.905*mu*dt.square())


def render(p,start,v,dx=0.):
    d = (X-centers(p,start,v)[...,None]-dx).abs()
    a = t.sigmoid((p[...,1,None,None]-d)/1.4)[...,None]
    c = p[:,:,None,None,2:]
    back = .78+a[:,0]*(c[:,0]-.78)
    return back+a[:,1]*(c[:,1]-back)


def generate(n,seed,moving=False,small=False):
    rng = t.Generator().manual_seed(seed)
    def rand(*shape):
        return t.rand(n,*shape,generator=rng)
    start = t.tensor([43.,310.])+rand(2)*30
    v = 1.32+.28*rand()
    true = t.cat([.035+.08*rand(2,1),13+8*rand(2,1),.1+.58*rand(2,3)],2)
    change = rand(2,3)<.52
    delta = (rand(2,5)*2-1).sign()*(.38+.72*rand(2,5))*SCALE
    if small:
        # Same image perturbations, smaller friction errors only.
        delta[...,0] *= .25
    prior = (true+delta*expand(change)).clamp(LOW,HIGH)
    # Independent nuisance factors. OOD: moving stripe and stronger shifts.
    dx = (rand()-.5)*(20 if moving else 10)*(rand()<.55)
    gain = 1-.36*rand()*(rand()<.55)
    obs = render(true,start,v,dx[:,None,None,None])*gain[:,None,None,None]
    stripe = rand() < (.5 if not moving else 1.)
    mid = 95+195*rand(1,1)
    if moving:
        mid = mid+(TIME[:,None]-.5)*t.where(rand(1,1)<.5,-180.,180.)
    mask = ((X-mid).abs()<(15+25*rand(1,1))) & stripe[:,None,None]
    obs = t.where(mask[...,None],.15+.65*rand(1,1,3),obs)
    return (prior,start,v,obs), (true,stripe,dx,gain)


def expand(groups):
    return t.cat([groups[...,:2],groups[...,2:].expand(*groups.shape[:-1],3)],-1)


def motion(x):
    d = (x-x.mean(1,keepdim=True)).square().sum(-1).add(1e-7).sqrt()
    return t.nn.functional.normalize(d @ K,dim=-1)


K = t.exp(-.5*((X[:,None]-X)/15)**2)


def correct(obs,prior,start,v):
    # Background dominates this 1D synthetic scene. Early positions constrain dx.
    gain = (obs[:,0].median(1).values.median(1).values/.78).clamp(.55,1.1)
    ref = obs/gain[:,None,None,None]
    template = render(prior,start,v)[:,:3]
    scores = []
    for dx in range(-10,11,2):
        shifted = translate(ref[:,:3],dx)
        scores.append((shifted-template).abs().clamp_max(.24).mean((1,2,3)))
    offset = t.stack(scores,1).argmin(1)*2-10
    return translate(ref,offset[:,None]),gain,offset


def translate(x,offset):
    u = (t.arange(80)+offset/4.8).clamp(0,79).expand(len(x),80)
    i = u.long()
    def sample(k):
        return t.gather(x,2,k[:,None,:,None].expand(-1,x.size(1),-1,3))
    return t.lerp(sample(i),sample((i+1).clamp_max(79)),(u-i)[:,None,:,None])


def fit(prior,start,v,ref,mode):
    p = prior.clone()
    target = motion(ref)
    m = s = 0.
    for i in range(1,25):
        p.requires_grad_()
        pred = render(p,start,v)
        e = pred-ref
        if mode=='robust':
            err = (e.square()+.0025).sqrt()
        else:
            err = e.square()
        rgb = err.mean((1,2,3)).sum()
        g = t.autograd.grad(rgb,p,retain_graph=mode=='split')[0]
        if mode=='split':
            gm = t.autograd.grad((motion(pred)-target).square().sum(),p)[0]
            g[...,0] = gm[...,0]
        m,s = .8*m+.2*g,.95*s+.05*g*g
        step = (m/(1-.8**i))/((s/(1-.95**i)).sqrt()+1e-9)
        p = (p.detach()-SCALE*(.115 if i<=16 else .035)*step).clamp(LOW,HIGH)
    return p


def proposals(prior,start,v,obs):
    corrected,gain,offset = correct(obs,prior,start,v)
    params = [prior]+[fit(prior,start,v,corrected if k=='robust' else obs,k) for k in NAMES[1:]]
    features = [gain[:,None],offset[:,None]/10,v[:,None],start/384]
    for p in params:
        pred = render(p,start,v)
        features.append(((p-prior)/SCALE).flatten(1))
        for ref in (obs,corrected):
            e = pred-ref
            maps = [e.square().mean(-1), (motion(pred)-motion(ref)).square()]
            for d in maps:
                features.append(d.reshape(len(p),4,4,80).mean((2,3)))
            # Signed gradients per parameter and time window, no target IDs.
            q = p.clone().requires_grad_()
            err = (render(q,start,v)-ref).square().mean((2,3))
            for part in err.chunk(4,dim=1):
                g = t.autograd.grad(part.sum(),q,retain_graph=True)[0]
                features.append((g*SCALE).flatten(1).asinh())
    return t.stack(params,1),t.cat(features,1)
