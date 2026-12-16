"""Fresh anchors. Fit nuisance and visual parameters on frame zero only.
Compare with joint and learned transfer on the same initial conditions.
"""
from learn_m6 import t,predict
from evaluate_m6 import visual
from worlds import jax,j,np,sys,Path,HELD,make,B,UNIT,LOW,HIGH
from attribution import propose,setup,measured,image,STEPS
from teach import mix,simulate,reset


@jax.jit
def visual_step(p,q,angle,tex,obs):
    def f(u):
        return image(p+u*j.asarray(UNIT),q[:,:1],angle,tex)
    zero = j.zeros(12)
    residual = (f(zero)-obs[:,:1]).reshape(len(p),-1)
    A = jax.jacfwd(f)(zero).reshape(len(p),-1,12)[:,:,5:]
    w = 1/j.sqrt(1+(residual/.09)**2)
    G = j.einsum('bni,bn,bnj->bij',A,w,A)
    h = j.einsum('bni,bn,bn->bi',A,w,residual)
    s = j.linalg.solve(G+.001*j.eye(7),-h[...,None])[...,0]
    return p.at[:,5:].set(j.clip(p[:,5:]+j.clip(s,-1,1)*j.asarray(UNIT[5:]),j.asarray(LOW[5:]),j.asarray(HIGH[5:])))


def process(d,case):
    p,q,angle = d['p'],d['q'],d['angle']
    y,tq,tex,noise = setup(d,case)
    obs = measured(y,tq,angle,tex,noise)
    c,x = propose(p,q,d['dq'],angle,tex,obs)
    z = j.asarray(p)
    result = dict(x=x,y=y,p=p,joint=c[:,2],angle=angle,tex=tex)
    for k in range(1,4):
        z = visual_step(z,q,angle,tex,obs)
        if k in (1,3):
            new,_ = propose(z,q,d['dq'],angle,tex,obs)
            result[f'first{k}'] = new[:,0]
    return {k:np.asarray(v) for k,v in result.items()}


def main(out):
    raw = dict(np.load(out/'fresh.npz'))
    rows = [process({k:v[s:s+B] for k,v in raw.items()},i)
            for s in range(0,len(raw['p']),B) for i in range(8)]
    d = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    states = t.load(out/'models.pt',weights_only=True,map_location='cpu')
    f,g = STEPS[predict(states['transfer'],t.Tensor(d['x']))].T
    d['transfer'] = mix(d['p'],d['joint'],f,g)
    choices = ['p','joint','transfer','first1','first3']
    np.savez(out/'fresh-decisions.npz',**{k:d[k] for k in choices})
    # Offline, one previously held impulse and novel view.
    y = d['y']
    bank = np.stack([y]+[d[k] for k in choices])
    poses = simulate(bank.reshape(-1,12),HELD[0]).reshape(*bank.shape[:2],31,7)
    tq = poses[0]
    stats = {}
    for key,q in zip(choices,poses[1:]):
        p = d[key]
        cm = 100*np.sqrt(((q[:,:,:3]-tq[:,:,:3])**2).sum(-1).mean(1))
        rgb = np.concatenate([np.asarray(visual(reset(y[s:s+B]),tq[s:s+B],
             reset(p[s:s+B]),q[s:s+B],d['angle'][s:s+B]-.54,d['tex'][s:s+B]))
             for s in range(0,len(p),B)])
        v = np.stack([cm,rgb[:,0],rgb[:,1],1000*abs(p[:,4]-y[:,4]),1000*abs(p[:,5]-y[:,5])],1)
        stats[key] = v.reshape(-1,8,B,5).transpose(0,2,1,3).reshape(-1,8,5)
        print(key,'cm RGB visual mass_g center_mm',stats[key].mean((0,1)).round(4))
        print(stats[key].mean(0).round(4))
    np.savez(out/'fresh-errors.npz',**stats)
    ids = np.random.default_rng(42).integers(64,size=(4000,64))
    for label in ('first1','first3'):
        diff = (stats[label]-stats['joint']).mean(1)
        print(label,'vs joint',np.quantile(diff[ids].mean(1),[.025,.975],axis=0).round(4))


if __name__=='__main__':
    out = Path(sys.argv[1])
    make(out,'fresh',range(14000,14002))
    main(out)
