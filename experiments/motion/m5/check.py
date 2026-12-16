"""Verify splits, impulse derivative, replay and frozen scoring."""
from experiment import (np,sys,Path,torch,j,jac,ACTIONS,HELD,generate,proposal,apply,N)


def seeds(world):
    return {world,world+10000,world+20000,world+21000,world+22000}


def check(out):
    train = set.union(*(seeds(i) for i in range(5100,5108)))
    test = set.union(*(seeds(i) for i in range(6900,6904)))
    assert train.isdisjoint(test) and len(train)==40 and len(test)==20
    assert set(ACTIONS).isdisjoint(HELD)
    d = np.load(out/'decisions.npz')
    prior,_,angle,_,est,clips = generate(6900)
    state = torch.load(out/'m5.pt',weights_only=True,map_location='cpu')
    p = prior
    for i,clip in enumerate(clips):
        cand,x,diag = proposal(p,angle,est,clip)
        w = j.asarray(apply(state,torch.tensor(np.asarray(x),dtype=torch.float32)).numpy())
        p = p+w*(cand-p)
        np.testing.assert_allclose(p,d['M5'][i+1,:N],rtol=1e-6,atol=1e-8)
    for i in (0,2):
        a = j.array(ACTIONS[i])
        deriv,_ = jac(prior,a)
        # 6/30 s free flight. d x / d m = -t J / m^2
        np.testing.assert_allclose(deriv[:,6,0,4],-.2*a[2]/prior[:,4]**2,atol=1e-9)
    assert np.isfinite(np.load(out/'offline.npy')).all()
    z = np.load(out/'errors.npz')
    for key,val in z.items():
        assert val.shape==(4,64) and np.isfinite(val).all()
        np.testing.assert_array_equal(val[0],z[key.split('_')[0]+'_M5'][0])
    print('PASS: independent seeds, held actions, impulse derivative, three-step replay, all metrics')
    import jax,mujoco
    print(sys.version,torch.__version__,jax.__version__,mujoco.__version__)


if __name__=='__main__':
    check(Path(sys.argv[1]))
