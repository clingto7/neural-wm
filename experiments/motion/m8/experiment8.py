"""M8 v1. Run sh experiments/motion/m8/run.sh. M7 v1 A/B/C, SI, impulses
in N s, frames 0:3:15 at 30 Hz. D is an optional foreground splat at
known depth -0.65 m. Train seeds 21000..21015, evaluation 22000..22005,
batch 16. No contact events. All scores on the independent M7 HELD action.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'m7'))
from scene7 import (t,np,worlds,image,score,X,Y,INPUT,FEEDBACK,HELD,
                    LOW,HIGH,RATE)
from torch import nn

ACTIONS = (INPUT, FEEDBACK, (.153,-.20))
DEPTH = -.65
N = 16
PATTERNS = dict(known='000',brief='100',twice='110',stable='111',late='011',
                new='001',shift='11m')
# Shift is a distractor absent on HELD. Also score opposite futures for 001 and 110.
def sample(seed):
    p,y,yaw,modes,_ = worlds(seed,N,3+2*(t.arange(N)%2))
    r = t.rand(N,6,generator=t.Generator().manual_seed(seed+50000))
    d = t.tensor([-.21,-.18,.075,.05,.05,.05])+r*t.tensor([.42,.58,.06,.57,.57,.57])
    return p,y,yaw,modes,d

def overlay(base,p,yaw,d,visible):
    x,z,r = d[:,:3].T
    c,s = yaw.cos(),yaw.sin()
    f = 41/(3+DEPTH*c-x*s)
    u,v = 18+p[:,0]+f*(c*x+s*DEPTH),10-f*z
    dist = (X-u[:,None,None]).square()+(Y-v[:,None,None]).square()
    a = .9*(-.5*dist/((f*r).square()+.16)[:,None,None]).exp()
    color = (p[:,1:2]*d[:,3:])[:,None,None,None,:]
    return base+(color-base)*(a*visible[:,None,None])[:,None,:,:,None]

def features(pred,obs):
    def norm(a):
        return a/(a.flatten(1).median(1).values[:,None,None,None,None]/.74)
    b,o = norm(pred),norm(obs)
    def stats(x):
        return [x.mean(1),x.amin(1),x.amax(1),x.median(1).values]
    return t.stack(stats((b-o).abs().mean(-1))+stats((.74-b).abs().mean(-1))
                   +stats((.74-o).abs().mean(-1))+[o.std(1).mean(-1)],-1)*5

def train():
    data = []
    for seed in range(21000,21016):
        p,y,yaw,modes,d = sample(seed)
        act = ACTIONS[seed%3]
        clean = image(y,yaw,modes,act)
        obs = overlay(clean,y,yaw,d,t.arange(N)%4!=0)
        # Paired RGB differences only, never use latent geometry or alpha labels.
        label = (obs-clean).abs().mean((1,4))>.035
        data.append((features(image(p,yaw,modes,act),obs).flatten(0,2),label.flatten()))
    x,y = [t.cat(v) for v in zip(*data)]
    net = nn.Sequential(nn.Linear(x.size(1),24),nn.SiLU(),nn.Linear(24,1))
    opt = t.optim.Adam(net.parameters(),lr=.01)
    for i in range(500):
        j = t.randint(len(x),(1024,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[j])[:,0],y[j].float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)

def update(p,yaw,modes,act,obs,method,net):
    w = 1.
    if method in ('mask','rule'):
        f = features(image(p,yaw,modes,act),obs)
        # Matched threshold baseline on median normalized residual.
        prob = (f[...,3]>.035*5).float() if method=='rule' else net(f).squeeze(-1).sigmoid()
        w = (1-prob[:,None,:,:,None])**2
    allow = t.ones_like(p)
    allow[:,47:] = modes[:,3:4]
    m = v = 0.
    for i in range(1,25):
        e = image(p.requires_grad_(),yaw,modes,act)-obs
        penalty = (e.square()+.04**2).sqrt() if method=='joint' else .04*t.log1p(e.square()/.08**2)
        g = t.autograd.grad((w*penalty).mean(),p)[0]*len(p)
        m,v = .8*m+.2*g,.95*v+.05*g.square()
        step = m/(1-.8**i)/((v/(1-.95**i)).sqrt()+1e-10)
        p = (p.detach()-allow*RATE*step*(1 if i<=12 else .45)).clamp(LOW,HIGH)
    if method not in ('mask','rule'):
        return p,None
    base = image(p,yaw,modes,act)
    return p,propose(base,obs,p,yaw,prob)

def propose(base,obs,p,yaw,prob):
    # Back-project the residual centroid onto the assumed foreground plane.
    weight = prob.square()
    total = weight.sum((1,2)).clamp_min(1e-6)
    u,v = [(weight*a).sum((1,2))/total for a in (X,Y)]
    c,s = yaw.cos(),yaw.sin()
    q = (u-18-p[:,0])/41
    x = (q*(3+DEPTH*c)-DEPTH*s)/(c+q*s)
    z = (10-v)*(3+DEPTH*c-x*s)/41
    d = t.stack([x,z]+[t.full_like(x,k) for k in (.10,.35,.35,.35)],1)
    lo,hi = t.tensor([-.9,-.7,.03,0,0,0]),t.tensor([.9,.7,.2,1,1,1])
    rate = t.tensor([.012,.012,.008,.045,.045,.045])
    active = t.ones_like(x)
    m = r = 0.
    for i in range(1,33):
        err = overlay(base,p,yaw,d.requires_grad_(),active)-obs
        g = t.autograd.grad(err.square().sum(),d)[0]
        m,r = .9*m+.1*g,.99*r+.01*g.square()
        d = (d.detach()-rate*m/(r.sqrt()+1e-8)*(1 if i<=16 else .25)).clamp(lo,hi)
    return d,total>6

def replay(p,yaw,modes):
    a=p.clone()
    a[:,:2]=t.tensor([0.,1.])
    return a,image(a,yaw+.43,modes,HELD)

def evaluate(p,y,yaw,modes,d,exists,policies):
    cm = score(p,y,yaw,modes)[:,:2].mean(1)
    a,base = replay(p,yaw,modes)
    b,clean = replay(y,yaw,modes)
    target = overlay(clean,b,yaw+.43,d,t.full_like(cm,exists))
    rows = {}
    for name,(cand,on) in policies.items():
        out = overlay(base,a,yaw+.43,cand,on)
        rgb = 255*(out-target).square().mean((1,2,3,4)).sqrt()
        rows[name] = t.stack([cm,rgb,on.float()],1)
    return rows

def trial(seed,net):
    start,y,yaw,modes,d = sample(seed)
    empty = t.zeros_like(d),t.zeros(N,dtype=t.bool)
    # Share computations for bit-identical observation prefixes.
    state = {'':({k:start for k in ('joint','robust','rule','mask')},empty,empty,empty)}
    results = {}
    for i,act in enumerate(ACTIONS):
        clean = image(y,yaw,modes,act)
        views = {'0':clean,'1':overlay(clean,y,yaw,d,t.ones(N))}
        moved = d.clone()
        moved[:,0] += t.where(d[:,0]>0,-.29,.29)
        views['m'] = overlay(clean,y,yaw,moved,t.ones(N))
        for key in sorted({s[:i+1] for s in PATTERNS.values()}):
            prior,prev,first,locked = state[key[:-1]]
            ps,proposals = {},{}
            for method,p in prior.items():
                ps[method],proposals[method] = update(p,yaw,modes,act,views[key[-1]],method,net)
            proposal = proposals['mask']
            cand,on = proposal
            agree = on & prev[1] & ((cand[:,:2]-prev[0][:,:2]).norm(dim=1)<.055)
            def keep(old,valid):
                return t.where(old[1][:,None],old[0],cand),old[1]|valid
            first,locked = keep(first,on),keep(locked,agree)
            state[key] = ps,proposal,first,locked
            # Offline only. Neither scores nor target values enter state.
            for k,p in ps.items():
                policies = {k:empty}
                if k=='rule':
                    policies['rule_add'] = proposals[k]
                if k=='mask':
                    policies.update(first=first,locked=locked,reversible=(cand,agree),
                                    current=proposal,rollback=(locked[0],locked[1]&agree))
                for policy,row in evaluate(p,y,yaw,modes,d,key[-1]=='1',policies).items():
                    results[key+'_'+policy] = row
                if key in ('001','110'):
                    for policy,row in evaluate(p,y,yaw,modes,d,key=='110',policies).items():
                        results[key+'alt_'+policy] = row
    return results

if __name__=='__main__':
    t.manual_seed(8)
    out = Path(sys.argv[1])
    net = train()
    t.save(net.state_dict(),out/'confidence.pt')
    batches = []
    for seed in range(22000,22006):
        batches.append(trial(seed,net))
        print(seed,flush=True)
    data = {k:t.cat([b[k] for b in batches]).numpy() for k in batches[0]}
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez(out/'scores.npz',**data)
    for name,key in PATTERNS.items():
        for k,v in data.items():
            if k.startswith(key+'_'):
                print(name,k,*np.round(v.mean(0),4))
