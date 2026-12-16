"""One step per observed intervention, no held action or hidden target in decisions."""
from experiment import (Path,sys,time,np,torch,j,jax,N,scale,lo,hi,apply,jac,render,
                        generate,proposal)
torch.set_num_threads(1)


@jax.jit
def normal(q,dq,angle,col,obs):
    ref = obs/(j.median(obs[:,0],axis=(1,2,3))/.78)[:,None,None,None,None]
    def image(p):
        return render(p[:,:19],angle,col)[:,:,::2,::2]
    base = image(q)
    A = j.stack([jax.jvp(image,(q,),(dq[...,i]*scale[i],))[1] for i in range(5)],-1)
    A = A.reshape(N,-1,5)
    e = (base-ref[:,:19,::2,::2]).reshape(N,-1)
    w = 1/j.sqrt(1+(e/.18)**2)
    return j.einsum('bni,bn,bnj->bij',A,w,A),j.einsum('bni,bn,bn->bi',A,w,e)


def joint(p,angle,est,clips):
    # One shared linearization at the prior, one new Jacobian per demonstration.
    G,h = 0.,0.
    for a,obs in clips:
        dq,q = jac(p,a)
        g,b = normal(q,dq,angle,est,obs)
        G,h = G+g,h+b
        step = j.linalg.solve(G+.008*j.eye(5),-h[...,None])[...,0]
        step = j.where(j.diagonal(G,axis1=1,axis2=2)>1e-10,step,0.)
        yield j.clip(p+scale*j.clip(step,-1.,1.),lo,hi)


def decide(p,angle,est,clips,models):
    history = {}
    cache = {}
    for mode in ('full','quarter','manual','M4','M5','latest','reverse','no_mass'):
        seq = [p]
        weights = []
        order = [2,1,0] if mode=='reverse' else [0,1,2]
        for i in order:
            cur = p if mode=='latest' else seq[-1]
            if cur is p and i in cache:
                cand,x,diag = cache[i]
            else:
                cand,x,diag = proposal(cur,angle,est,clips[i])
                if cur is p:
                    cache[i] = cand,x,diag
            if mode=='full':
                w = j.ones_like(p)
            elif mode=='quarter':
                w = j.ones_like(p)*.25
            elif mode=='manual':
                # Drop: damping, gravity, stiffness. Slide: friction. Impulse: mass.
                w = j.broadcast_to(j.array([[1,0,1,1,0],[0,1,0,0,0],[0,0,0,0,1]])[i],p.shape)
            else:
                state = models['M4' if mode=='M4' else 'M5']
                w = j.asarray(apply(state,torch.tensor(np.asarray(x),dtype=torch.float32)).numpy())
                if mode=='no_mass':
                    w = w.at[:,4].set(0.)
            seq.append(cur+w*(cand-cur))
            weights.append(w)
        history[mode] = np.stack(seq)
        history[mode+'_weights'] = np.stack(weights)
    history['joint'] = np.stack([p,*joint(p,angle,est,clips)])
    np.testing.assert_allclose(history['full'][1],history['joint'][1],atol=1e-6)
    return history


def main(out,m4):
    models = {'M4':torch.load(m4,map_location='cpu',weights_only=True)[0]['mixed'],
              'M5':torch.load(out/'m5.pt',map_location='cpu',weights_only=True)}
    rows,targets = [],[]
    for seed in range(6900,6904):
        p,target,angle,_,est,clips = generate(seed)
        start = time.monotonic()
        result = decide(p,angle,est,clips,models)
        rows.append(result)
        targets.append(np.asarray(target))
        print(seed,'seconds',round(time.monotonic()-start,2),flush=True)
    data = {k:np.concatenate([r[k] for r in rows],axis=1) for k in rows[0]}
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez(out/'decisions.npz',**data)
    np.save(out/'offline.npy',np.concatenate(targets))


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
