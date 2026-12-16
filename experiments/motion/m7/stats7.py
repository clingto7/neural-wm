"""One paired row per independent base world, preserving all seven conditions."""
from scene7 import Path,sys,np,CASES
from fit7 import SCHEDULES


def main(out):
    z = np.load(out/'metrics.npz')
    labels = ['keep',*SCHEDULES,'learned']
    idx = np.random.default_rng(42).integers(128,size=(4000,128))
    def report(key,d):
        ci = np.quantile(d[idx].mean(1),[.025,.975])
        print(key,round(float(d.mean()),4),ci.round(4))
    a = np.stack([z[k] for k in CASES])
    assert np.isfinite(a).all() and a.shape==(7,128,6,9)
    print('A cm / B cm / RGB / dx px / A mass g / g / center mm / color / alpha')
    print('per-case comparison. mean B only when present')
    mean = a.mean(0)
    mean[:,:,1] = a[[1,3,4,5,6],:,:,1].mean(0)
    for i,name in enumerate(labels):
        print(name,mean[:,i].mean(0).round(4))
    for k in [1,2,3,4,5]:
        for first,second in [('one','two'),('one','one_fixed'),('two','two_fixed'),
                             ('two_fixed','two_wrong'),('two_wrong','two_free'),
                             ('two_fixed','blocked')]:
            diff = z[second][:,k]-z[first][:,k]
            for j in [0,3]:
                report((labels[k],second+' minus '+first,['cm','px'][j==3]),diff[:,j])
    for k in range(1,5):
        for j in [0,2,3]:
            report(('learn minus '+labels[k],j),mean[:,5,j]-mean[:,k,j])
    print('conditional lower bound: min A cm among four orders',a[:,:,1:5,0].min(-1).mean())
    print('A changed when correct > 5g / wrong initial, final g')
    from scene7 import worlds,t
    batch = [worlds(18000+k,16,0) for k in range(8)]
    same = t.cat([p[:,2]==y[:,2] for p,y,*_ in batch]).numpy()
    print('initially right',same.sum())
    for i,name in enumerate(labels):
        print(name,(a[:,same,i,4]>5).mean().round(4),a[:,~same,i,4].mean().round(4))


if __name__=='__main__':
    main(Path(sys.argv[1]))
