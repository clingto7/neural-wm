"""M4. 5C ID 3, 960 Hz, 0..30 @30 fps. b, mu, g (m/s²), k, mass (kg).
A is an estimated anchor. F fits B to A, R fits A to B. The two sides
use the same action, camera and nuisance. Test targets are never training anchors.
"""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'m3'))
from scene import jax,j,roll,jac,render,observe,cost

scale = j.array([18.,.011,.75,8500.,.06])
lo = j.array([6.,.002,7.,22000.,.08])
hi = j.array([105.,.065,12.,60000.,.38])
N = 16


def anchors(seed,n):
    r = np.random.default_rng(seed)
    return (j.asarray(r.uniform([24,.014,9.,33000,.15],[70,.04,10.4,47000,.27],(n,5))),
            j.asarray(r.uniform(-.45,.65,n)),j.asarray(r.uniform(.13,.65,(n,3))))


def pair(anchor,seed,k):
    a,angle,color = anchor
    r = np.random.default_rng(seed)
    def u(*shape):
        return j.asarray(r.random((N,*shape)))
    d = j.sign(u(5)-.5)*(.15+.85*u(5))*scale*(u(5)<.7)
    b = j.clip(a+d*(j.arange(5)<k),lo,hi)
    gap,v = .25+.2*u(),.39+.26*u()
    noise = j.stack([.65+.35*u(),2.4*u()-1.2,36+14*u(),44*u()-22,
                     (2+4*u())*(u()<.65),.15+.55*u()],1)
    return a,b,(gap,v,angle,color,j.clip(color+.24*u(3)-.12,.05,.8),noise)


@jax.jit
def features(q,dq,angle,col,obs,active):
    # Shared per-coordinate features with no fixed-length concatenation of the other parameters.
    ref = obs/(j.median(obs[:,0],axis=(1,2,3))/.78)[:,None,None,None,None]
    def image(p):
        return render(p[:,:19],angle,col)[:,:,::2,::2]
    base = image(q)
    A = j.stack([jax.jvp(image,(q,),(dq[...,i]*scale[i],))[1] for i in range(5)],-1)
    A = A.reshape(N,19,-1,5)*active
    e = (base-ref[:,:19,::2,::2]).reshape(N,19,-1)
    w = 1/j.sqrt(1+(e/.18)**2)
    G = j.einsum('btni,btn,btnj->bij',A,w,A)
    h = j.einsum('btni,btn,btn->bti',A,w,e)
    diag = j.diagonal(G,axis1=1,axis2=2)
    step = j.clip(j.linalg.solve(G+.008*j.eye(5),-h.sum(1)[...,None])[...,0],-1.,1.)
    # Suppress numerically unobservable coordinates.
    step = j.where(diag>1e-10,step,0.)
    norms = j.sqrt(diag+1e-10)
    corr = G/(norms[:,:,None]*norms[:,None,:])
    cross = (abs(corr)*(1-j.eye(5))).max(-1)
    z = [step,abs(step),j.log1p(diag),cross,h.sum(1)/norms,
         h.sum(1)/(abs(h).sum(1)+1e-8),j.sum(G*step[:,None,:],2)/norms]
    for l,r in [(0,7),(7,11),(11,15),(15,19)]:
        z.extend([h[:,l:r].sum(1)/norms,(A[:,l:r]**2).sum((1,2))/(diag+1e-8),
                  j.broadcast_to(abs(e[:,l:r]).mean((1,2))[:,None],step.shape)])
    return step,j.stack(z,-1),diag


def build(prior,truth,inputs,k,teach):
    gap,v,angle,col,est,noise = inputs
    qt = roll(truth,gap,v)
    obs = observe(qt,angle,col,noise)
    dq,q = jac(prior,gap,v)
    step,x,diag = features(q,dq,angle,est,obs,j.arange(5)<k)
    new = j.clip(prior+scale*step,lo,hi)
    data = dict(x=x[:,:k],p=prior,proposal=new,sens=diag)
    if teach:
        # Credit conditional on every other coordinate being updated.
        clean = render(qt,angle,col)
        def loss(p):
            return cost(roll(p,gap,v),angle,est,clean)
        full = loss(new)
        data['gain'] = j.stack([loss(new.at[:,i].set(prior[:,i]))-full for i in range(k)],1)
    else:
        data['truth'] = truth  # Scoring only, separated before fitting
    return {name:np.asarray(z) for name,z in data.items()}


def save(out,key,rows):
    data = {n:np.concatenate([r[n] for r in rows]) for n in rows[0]}
    assert all(np.isfinite(v).all() for v in data.values())
    if 'truth' in data:
        np.save(out/(key+'-offline.npy'),data.pop('truth'))
    np.savez(out/(key+'.npz'),**data)
    print(key,len(data['p']),flush=True)


def main(out):
    out.mkdir(exist_ok=True,parents=True)
    local = anchors(4100,N)
    for name,count in [('global',12),('local',8)]:
        f,r = [],[]
        for i in range(count):
            anc = anchors(100+i,N) if name=='global' else local
            a,b,inputs = pair(anc,(500 if name=='global' else 1500)+i,3)
            f.append(build(b,a,inputs,3,True))
            r.append(build(a,b,inputs,3,True))
            print(name,i,flush=True)
        save(out,name+'F',f)
        save(out,name+'R',r)
    # Anchor-specific synthetic practice does not see these perturbations.
    for k in (3,5):
        rows = []
        for i in range(8):
            a,b,inputs = pair(local,2500+i,k)
            rows.append(build(a,b,inputs,k,False))
        save(out,'test'+str(k),rows)


if __name__=='__main__':
    main(Path(sys.argv[1]))
