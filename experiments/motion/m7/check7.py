"""Verify matching inputs, differentiability, visibility and replay."""
from scene7 import Path,sys,t,np,worlds,observe,score,image,CASES,INPUT,FEEDBACK,HELD
from experiment7 import candidates,select
from fit7 import optimize


def main(out):
    assert len({INPUT,FEEDBACK,HELD})==3
    states = t.load(out/'order.pt',weights_only=True,map_location='cpu')
    estimates,choices,metrics = [np.load(out/(name+'.npz')) for name in ['estimates','choices','metrics']]
    base = worlds(18000,16,0)
    for i,name in enumerate(CASES):
        batch = worlds(18000,16,i)
        p,y,yaw,modes,noise = batch
        t.testing.assert_close(y,base[1])
        t.testing.assert_close(p[:,:47],base[0][:,:47])
        z,f = candidates(batch)
        np.testing.assert_allclose(z.numpy(),estimates[name][:16],atol=1.e-6)
        np.testing.assert_array_equal(select(states,f),choices[name][:16])
        # Run only the chosen order after one probe; no access to candidate scores.
        obs = observe(y,yaw,modes,noise)
        _,probe = optimize(p,yaw,modes,obs,t.zeros(16,dtype=t.long),trace=True,steps=1)
        order = select(states,probe)
        actual,_ = optimize(p,yaw,modes,obs,order)
        t.testing.assert_close(actual,z[t.arange(16),order])
        assert t.equal(z[:,:,47:],p[:,None,47:].expand(-1,4,-1)) or name=='two_free'
        if name in ['one','one_fixed']:
            assert t.equal(z[:,:,26:47],p[:,None,26:47].expand(-1,4,-1))
        saved = metrics[name]
        np.testing.assert_array_equal(saved[np.arange(len(saved)),choices[name]+1],saved[:,-1])
    p,_,yaw,modes,_ = worlds(18000,16,3)
    p = p.double().requires_grad_()
    yaw = yaw.double()
    modes = modes.double()
    rgb = image(p,yaw,modes)
    grad = t.autograd.grad(rgb[:,0].sum(),p,retain_graph=True)[0]
    assert grad[:,2:5].abs().max()==0.
    g = t.autograd.grad(rgb.square().sum(),p)[0]
    for i in [0,2,4,5,7,11,26,47]:
        h = t.zeros_like(p)
        h[0,i] = 1.e-6
        with t.no_grad():
            fd = (image(p+h,yaw,modes).square().sum()-image(p-h,yaw,modes).square().sum())/2.e-6
        t.testing.assert_close(fd,g[0,i],rtol=1.e-4,atol=1.e-4)
    for name in ['duration','robust']:
        assert all(np.isfinite(v).all() for v in np.load(out/(name+'.npz')).values())
    print('PASS: paired inputs, hidden/fixed objects, decisions, 7 batch replays, 8 derivatives, finite metrics')
    print(sys.version,t.__version__,np.__version__)


if __name__=='__main__':
    main(Path(sys.argv[1]))
