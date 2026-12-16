"""Offline-only held action scoring and mass/old-task diagnostics."""
from experiment import np,sys,j,Path,HELD,roll


def evaluate(out):
    data = np.load(out/'decisions.npz')
    theta = np.load(out/'offline.npy')
    names = [name for name in data.files if not name.endswith('_weights')]
    prior = data['M5'][0]
    assert len(theta)==64
    for name in names:
        assert data[name].shape==(4,64,5)
        np.testing.assert_array_equal(prior,data[name][0])
    np.testing.assert_allclose(data['M5'][:3],data['no_mass'][:3],atol=1e-8)
    np.testing.assert_allclose(data['M5'][-1,:,:4],data['no_mass'][-1,:,:4],atol=1e-8)
    print('MAE b mu g k mass_g')
    for name in names:
        mae = np.abs(data[name]-theta).mean(1)*np.array([1,1,1,1,1000])
        print(name,mae.round(5))
    print('M5 mean weights',data['M5_weights'].mean(1))
    print('mass corrections',np.sum(np.abs(np.diff(data['M5'][:,:,4],axis=0))>1.e-8,axis=1))
    print('mass MAE initially right/wrong (g)')
    for mask in [theta[:,4]==prior[:,4],theta[:,4]!=prior[:,4]]:
        print(mask.sum(),(1000*abs(data['M5'][:,mask,4]-theta[mask,4]).mean(1)).round(3))
    # Reuse identical whole batches across methods and prefixes.
    errors = {}
    diagnostics = {}
    for key,action in zip(['low','slide','impulse'],HELD):
        a = j.array(action)
        def run(p):
            return np.asarray(roll(j.asarray(p),a))[:,:,:3]
        ref = run(theta)
        cache = {}
        def score(p):
            k = p.tobytes()
            if k not in cache:
                q = run(p)
                z = 100*np.sqrt(((q-ref)**2).sum(-1).mean(1))
                assert np.isfinite(z).all()
                cache[k] = z
            return cache[k]
        print(key,'mean RMSE cm, stage 0/1/2/3')
        for name in names:
            z = np.stack([score(p) for p in data[name]])
            errors[key+'_'+name] = z
            print(name,z.mean(1).round(4),flush=True)
        diagnostics[key] = ref
    np.savez(out/'errors.npz',**errors)
    print('final mean cm over three held actions, p90 per-world mean, >1cm worse %')
    keys = list(diagnostics)
    agg = {}
    for name in names:
        z = np.stack([errors[key+'_'+name] for key in keys])
        agg[name] = z.mean(0)
        print(name,agg[name].mean(1).round(3),round(np.quantile(agg[name][-1],.90),3),
              round(100*((z[:,-1]-z[:,0])>1).mean(),2))
    idx = np.random.default_rng(42).integers(64,size=(4000,64))
    def compare(name,d):
        print(name,round(d.mean(),4),np.quantile(d[idx].mean(1),[.025,.975]).round(4))
    print('paired delta cm and 95% bootstrap')
    for name in names:
        compare('M5 minus '+name,agg['M5'][-1]-agg[name][-1])
    compare('M5 minus initial',agg['M5'][-1]-agg['M5'][0])
    for key in keys:
        z = errors[key+'_M5']
        compare(key+' third minus second',z[3]-z[2])
        compare(key+' final minus initial',z[3]-z[0])
    compare('mass contribution on impulse',errors['impulse_M5'][-1]-errors['impulse_no_mass'][-1])


if __name__=='__main__':
    evaluate(Path(sys.argv[1]))
