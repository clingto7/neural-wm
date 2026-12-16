"""M3 v1. 5C MJX sphere ID 3, 960Hz. Frames 0..30, 30 Hz, meters.
Gravity and collision geometry known. Vary damping b, friction mu, camera,
color, gap, speed. Observation is synthetic projected RGB, no pose labels.
"""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'calibration'))
from spin_probe import jax,jnp as j,dynamics

sim,diff = dynamics()
roll = jax.jit(jax.vmap(sim))
jac = jax.jit(jax.vmap(diff))
Y,X = j.mgrid[0:36,0:64]+.5
SCALE = j.array([22.,.012])
# 0 keep both, 1 update b only, 2 update mu only, 3 update both
MASK = j.array([[0,0],[1,0],[0,1],[1,1]])


def render(q,angle,color):
    eye = j.stack([2.1*j.sin(angle),-2.1*j.cos(angle),j.full_like(angle,1.42)],1)
    z = j.array([0.,0.,.85])-eye
    z = z/j.linalg.norm(z,axis=1,keepdims=True)
    x = j.cross(z,j.array([0.,0.,1.]))
    x = x/j.linalg.norm(x,axis=1,keepdims=True)
    cam = j.stack([x,j.cross(z,x),z],1)
    u,v,d = j.einsum('bti,bji->jbt',q[:,:,:3]-eye[:,None],cam)
    f = 60.8/d
    r = j.sqrt((X-32-(f*u)[...,None,None])**2+(Y-18-(f*v)[...,None,None])**2+1e-8)
    a = jax.nn.sigmoid(((.0865*f)[...,None,None]-r)/.34)
    return .78+a[...,None]*(color[:,None,None,None,:]-.78)


def disturb(raw,noise):
    gain,shift,left,speed,width,value = [z[:,None,None,None] for z in noise.T]
    x = X-shift
    i = j.clip(x-.5,0,62.999)
    def sample(k):
        return j.take_along_axis(raw,k.astype(int)[...,None],axis=3)
    img = sample(j.floor(i))*(1-i%1)[...,None]+sample(j.floor(i)+1)*(i%1)[...,None]
    bar = abs(X-left-speed*(j.arange(raw.shape[1])[None,:,None,None]/30-.5))<width
    return j.where(bar,value,gain*img.mean(-1))[...,None]+j.where(
        bar[...,None],0.,gain[...,None]*(img-img.mean(-1,keepdims=True)))


@jax.jit
def observe(q,angle,color,noise):
    return disturb(render(q,angle,color),noise)


@jax.jit
def propose(q,dq,angle,color,obs):
    # One damped Gauss-Newton step on RGB. First 19 frames reduce late contact switches.
    # Background is uniform. Median gives an exposure estimate.
    gain = j.median(obs[:,0],axis=(1,2,3))/.78
    ref = obs/gain[:,None,None,None,None]
    def image(pose):
        return render(pose[:,:19],angle,color)
    base = image(q)
    J = j.stack([jax.jvp(image,(q,),(dq[...,i]*SCALE[i],))[1] for i in range(2)],-1)
    A = J.reshape(len(q),-1,2)
    e = (base-ref[:,:19]).reshape(len(q),-1)
    w = 1/j.sqrt(1+(e/.18)**2)
    G = j.einsum('bni,bn,bnj->bij',A,w,A)
    h = j.einsum('bni,bn,bn->bi',A,w,e)
    step = j.linalg.solve(G+.02*j.eye(2),-h[...,None])[...,0]
    aux = j.stack([gain,G[:,0,0],G[:,1,1],G[:,0,1],h[:,0],h[:,1]],1)
    return SCALE*j.clip(step,-1.,1.),aux


@jax.jit
def comparison(q,base,angle,color,obs):
    img = render(q,angle,color)
    ref = obs/(j.median(obs[:,0],axis=(1,2,3))/.78)[:,None,None,None,None]
    err = abs(img-ref).mean(-1)
    change = abs(img-base).mean(-1)
    stats = []
    for a in [err,change,err*change,err**2]:
        for lo,hi in [(0,7),(7,12),(12,19),(19,25),(25,31)]:
            stats.append(a[:,lo:hi].mean((1,2,3)))
    return j.stack(stats,1)


@jax.jit
def cost(q,angle,color,ref):
    return ((render(q,angle,color)-ref)**2).mean((1,2,3,4))


def candidates(prior,gap,v,angle,color,obs):
    dq,q = jac(prior,gap,v)
    step,aux = propose(q,dq,angle,color,obs)
    p = j.clip(prior+step,j.array([5.,.001]),j.array([130.,.08]))
    choices = prior[:,None,:]+MASK*(p-prior)[:,None,:]
    base = render(q,angle,color)
    vals = [prior,p,p-prior,aux,gap[:,None],v[:,None],angle[:,None]]
    poses = []
    for i in range(4):
        pose = roll(choices[:,i],gap,v) if i else q
        poses.append(pose)
        vals.append(comparison(pose,base,angle,color,obs))
    return choices,j.concatenate(vals,1),poses


def generate(seed,n,moving,small):
    rng = np.random.default_rng(seed)
    def u(lo,hi,*shape):
        return j.asarray(rng.uniform(lo,hi,(n,*shape)))
    truth = j.stack([u(19,72),u(.009,.034)],1)
    drift = u(.35,1.1,2)*j.sign(u(-1,1,2))*(u(0,1,2)<.62)*SCALE
    prior = j.clip(truth+drift*(.28 if small else 1.),j.array([5.,.001]),j.array([130.,.08]))
    angle = u(-.38,.63)
    color = u(.1,.65,3)
    est = j.clip(color+u(-.14,.14,3),.05,.75)
    def action():
        gap,v = u(.25,.46),u(.39,.65)
        noise = j.stack([u(.62,1),u(-1.3,1.3),u(35,51),u(-24,24)*moving,
                         u(2,6)*(u(0,1)<(.95 if moving else .5)),u(.12,.7)],1)
        return gap,v,noise
    return truth,prior,angle,color,est,action(),action()


def batch(seed,n,train,moving,small):
    truth,prior,angle,color,est,a,b = generate(seed,n,moving,small)
    gap,v,noise = a
    oracle = roll(truth,gap,v)
    obs = observe(oracle,angle,color,noise)
    choices,x,poses = candidates(prior,gap,v,angle,est,obs)
    if train:
        clean = render(oracle,angle,color)
        same = j.stack([cost(q,angle,est,clean) for q in poses],1)
        gap2,v2,noise2 = b
        other = observe(roll(truth,gap2,v2),angle,color,noise2)
        future = j.stack([cost(roll(choices[:,i],gap2,v2),angle,est,other) for i in range(4)],1)
        noisy = j.stack([cost(q,angle,est,obs) for q in poses],1)
        return dict(x=x,clean=same,future=future,noisy=noisy)
    # Strictly offline. Held action has lower gap and higher velocity.
    gap3,v3 = j.full((n,),.18),j.full((n,),.73)
    y = roll(truth,gap3,v3)[:,:,:3]
    rms = []
    for i in range(4):
        d = roll(choices[:,i],gap3,v3)[:,:,:3]-y
        rms.append(100*j.sqrt(j.mean(j.sum(d*d,-1),-1)))
    return dict(x=x,cm=j.stack(rms,1),moving=np.full(n,moving),small=np.full(n,small))


if __name__=='__main__':
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    for name,count,start in [('train',24,1000),('test',16,2000)]:
        rows = []
        for k in range(count):
            values = batch(start+k,32,name=='train',bool(k%2),bool(k%4>=2))
            rows.append({key:np.asarray(v) for key,v in values.items()})
            if k%4==3: print(name,len(rows)*32,flush=True)
        data = {key:np.concatenate([r[key] for r in rows]) for key in rows[0]}
        assert all(np.isfinite(v).all() for v in data.values())
        np.savez(out/(name+'.npz'),**data)
