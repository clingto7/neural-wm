"""One spherical Gaussian, first-order isotropic perspective footprint.
Robust scaled joint GN, identifiable components measured by block ablations.
"""
from worlds import jax,j,np,Path,sys,UNIT,LOW,HIGH,B
Y,X = j.mgrid[.5:36:2,.5:64:2]  # 2-pixel sampling of 64x36
STEPS = np.array([(p,g) for p in (0.,.5,1.) for g in (0.,.5,1.)])
ACTIVE = j.array([[1]*5+[0]*7,[1]*10+[0]*2,[1]*12,[0]*5+[1]*7,[0]*10+[1]*2],float)
# physics only, physics+Gaussian, all, camera+Gaussian, camera


def image(p,q,angle,texture):
    eye = j.stack([2.1*j.sin(angle),-2.1*j.cos(angle),j.full_like(angle,1.42)],1)
    z = j.array([0.,0.,.85])-eye
    z = z/j.linalg.norm(z,axis=1,keepdims=True)
    x = j.cross(z,j.array([0.,0.,1.]))
    x = x/j.linalg.norm(x,axis=1,keepdims=True)
    cam = j.stack([x,j.cross(z,x),z],1)
    w,i,k,l = j.moveaxis(q[:,:,3:7],-1,0)
    axis = j.stack([1-2*(k*k+l*l),2*(i*k+w*l),2*(i*l-w*k)],-1)
    xyz = q[:,:,:3]+axis*p[:,None,5:6]
    u,v,d = j.einsum('bti,bji->jbt',xyz-eye[:,None],cam)
    f = 60.8/j.maximum(d,.1)
    xx = X-p[:,10,None,None,None]
    r2 = (xx-32-(f*u)[...,None,None])**2+(Y-18-(f*v)[...,None,None])**2
    alpha = .93*j.exp(-.5*r2/((f*p[:,6,None])[...,None,None]**2+.09))
    bg = .72+texture[:,None,None,None]*(.085*j.sin(.58*xx)+.06*j.cos(.34*xx+.5*Y))
    rgb = bg[...,None]+alpha[...,None]*(p[:,None,None,None,7:10]-bg[...,None])
    return p[:,11,None,None,None,None]*rgb


@jax.jit
def measured(y,q,angle,texture,noise):
    obs = image(y,q,angle,texture)
    left,speed,width,value = [z[:,None,None,None] for z in noise.T]
    stripe = j.abs(X-left-speed*(j.arange(31)[None,:,None,None]/30-.5))<width
    return j.where(stripe[...,None],value[...,None],obs)


@jax.jit
def propose(p,q,dq,angle,texture,obs):
    # All local derivatives evaluated at current estimate. No target masks.
    def f(u):
        delta = u*j.asarray(UNIT)
        pose = q[:,:19:2]+j.einsum('btik,k->bti',dq[:,:19:2],delta[:5])
        return image(p+delta,pose,angle,texture)
    zero = j.zeros(12)
    residual = f(zero)-obs[:,:19:2]
    A = jax.jacfwd(f)(zero).reshape(len(p),10,-1,12)
    e = residual.reshape(len(p),10,-1)
    w = 1/j.sqrt(1+(e/.09)**2)
    G = j.einsum('btni,btn,btnj->bij',A,w,A)
    h = j.einsum('btni,btn,btn->bti',A,w,e)
    def solve(mask):
        g = G*mask[None,:,None]*mask[None,None,:]
        s = j.linalg.solve(g+.012*j.eye(12),-h.sum(1)[...,None]*mask[None,:,None])[...,0]
        return j.clip(s,-1.,1.)
    steps = jax.vmap(solve)(ACTIVE).swapaxes(0,1)
    candidates = j.clip(p[:,None]+steps*j.asarray(UNIT),j.asarray(LOW),j.asarray(HIGH))
    step = steps[:,2]
    norm = j.sqrt(j.diagonal(G,axis1=1,axis2=2)+1e-8)
    corr = G/norm[:,None,:]/norm[:,:,None]
    pieces = [step,abs(step),j.log1p(norm),h.sum(1)/norm,
              h.sum(1)/(abs(h).sum(1)+1e-8),steps[:,0],steps[:,1]]
    for a,b in [(0,1),(1,4),(4,7),(7,10)]:
        pieces.extend([h[:,a:b].sum(1)/norm,abs(e[:,a:b]).mean(-1)])
    for a,b in [(0,5),(5,10),(10,12)]:
        pieces.append(abs(corr[:,:,a:b]*(1-j.eye(12))[None,:,a:b]).max(2))
    return candidates,j.concatenate(pieces,1)


def setup(data,mode):
    p,y = data['p'],data['y']
    n = len(p)
    masks = np.array([[0]*10+[1]*2,[0]*6+[1]*4+[0]*2,[0]*5+[1]+[0]*6,
                      [0]*4+[1]+[0]*7,[1]*5+[0]*7,[1]*12,[1]*12,[1]*12])
    case = np.asarray(mode)+np.zeros(n,dtype=int)
    y = np.where(masks[case],y,p)
    q = np.where((case==3)[:,None,None],data['mass'],
                 np.where((case>=4)[:,None,None],data['physics'],data['q']))
    noise = data['noise'].copy()
    noise[:,2] *= (case==6)
    return y,q,(case!=7).astype(float),noise


def make(d,mode):
    y,q,tex,noise = setup(d,mode)
    a,p = d['angle'],d['p']
    obs = measured(y,q,a,tex,noise)
    c,x = propose(p,d['q'],d['dq'],a,tex,obs)
    return dict(p=p,c=np.asarray(c),x=np.asarray(x),angle=a,noise=noise,
                tex=tex,y=y,q=q)


def prepare(out):
    for split in ['train','test']:
        d = dict(np.load(out/(split+'.npz')))
        rows = []
        for start in range(0,len(d['p']),B):
            subset = {k:v[start:start+B] for k,v in d.items()}
            for case in (range(8) if split=="test" else [(np.arange(B)+start//B+s)%8 for s in (0,3)]):
                rows.append({**make(subset,case),'case':np.full(B,case)})
        data = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
        assert all(np.isfinite(v).all() for v in data.values())
        print(split,data['x'].shape)
        if split=='test':
            np.savez(out/'targets.npz',y=data.pop('y'),q=data.pop('q'))
        np.savez(out/(split+'-features.npz'),**data)


if __name__=='__main__':
    prepare(Path(sys.argv[1]))
