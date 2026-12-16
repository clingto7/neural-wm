"""Read hidden targets only after every policy's weights have been frozen."""
from bank import Path,sys,np,j,roll,N


def simulate(p,h,v):
    return np.concatenate([np.asarray(roll(j.asarray(a),j.full(N,h),j.full(N,v)))[:,:,:3]
                           for a in np.split(p,len(p)//N)])


def run(out,k):
    data = np.load(out/f'test{k}.npz')
    p,d = data['p'],data['proposal']-data['p']
    rules = np.load(out/f'weights{k}.npz')
    truth = np.load(out/f'test{k}-offline.npy')
    print('parameters',k,'median sensitivity',np.median(data['sens'],axis=0),
          'max mass step',abs(d[:,-1]).max())
    print('mean mixed weight',rules['mixed'].mean(0))
    assert np.allclose(p,np.tile(p[:16],(8,1)))
    for action,h,v in [('low',.18,.73),('slide',0.,.52)]:
        ref = simulate(truth,h,v)
        err = {}
        print(k,action,'mean cm, p90 cm, >1cm regression %, paired delta vs mixed [95% CI]')
        for name,w in rules.items():
            pars = p.copy()
            pars[:,:k] += d[:,:k]*w
            diff = simulate(pars,h,v)-ref
            err[name] = 100*np.sqrt((diff**2).sum(-1).mean(1))
        rng = np.random.default_rng(42)
        ids = rng.integers(16,size=(4000,16))
        for name,z in err.items():
            assert np.isfinite(z).all()
            by_anchor = (z-err['mixed']).reshape(8,16).mean(0)
            ci = np.quantile(by_anchor[ids].mean(1),[.025,.975])
            print(name,round(z.mean(),4),round(np.quantile(z,.9),4),
                  round(100*np.mean(z>err['keep']+1),2),round(by_anchor.mean(),4),ci.round(4))
        np.savez(out/f'errors{k}-{action}.npz',**err)


if __name__=='__main__':
    out = Path(sys.argv[1])
    for k in (3,5):
        run(out,k)
