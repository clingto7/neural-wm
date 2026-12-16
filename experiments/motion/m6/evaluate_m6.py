"""Offline-only. 96 distinct anchors, paired corruptions. New camera, pristine exposure."""
from worlds import np,sys,Path,HELD,CASES,jax,j,B
from teach import simulate,reset,image,STEPS


@jax.jit
def visual(y,tq,p,q,angle,tex):
    ref = image(y,tq,angle,tex)
    def rgb(z):
        return 255*j.sqrt(((image(p,z,angle,tex)-ref)**2).mean((1,2,3,4)))
    return j.stack([rgb(q),rgb(tq)],1)


def evaluate(out):
    data = np.load(out/'test-features.npz')
    decisions,idx = [np.load(out/(name+'.npz')) for name in ('decisions','indices')]
    y = np.load(out/'targets.npz')['y']
    results = {}
    angle = data['angle']-.54
    tex = data['tex']
    for i,action in enumerate(HELD):
        tq = simulate(y,action)
        bank = np.load(out/f'replay{i}.npy')
        for name in decisions.files:
            q = bank[idx[name],np.arange(len(y))]
            p = decisions[name]
            cm = 100*np.sqrt(((q[:,:,:3]-tq[:,:,:3])**2).sum(-1).mean(1))
            metrics = [cm]
            if i==0:
                rgb = np.concatenate([np.asarray(visual(reset(y[s:s+B]),tq[s:s+B],
                      reset(p[s:s+B]),q[s:s+B],angle[s:s+B],tex[s:s+B]))
                      for s in range(0,len(p),B)])
                metrics += [*rgb.T,1000*abs(p[:,4]-y[:,4]),abs(p[:,10]-y[:,10]),
                            1000*abs(p[:,5]-y[:,5]),abs(p[:,7:10]-y[:,7:10]).mean(1)]
            results.setdefault(name,[]).extend(metrics)
    results = {k:np.stack(z,1) for k,z in results.items()}
    for z in results.values():
        assert np.isfinite(z).all()
    np.savez(out/'metrics.npz',**results)
    print('impulse_cm RGB_RMSE visual_RMSE mass_g shift_px center_mm color_MAE drop_cm slide_cm')
    for case in range(-1,8):
        mask = data['case']==case if case>=0 else data['case']>=0
        print('---',CASES[case] if case>=0 else 'mean')
        for name,z in results.items():
            print(name,*z[mask].mean(0).round(4))
    rng = np.random.default_rng(42)
    boot = rng.integers(96,size=(4000,96))
    for k in ['joint','half','observed','clean','keep']:
        delta = (results['transfer']-results[k]).reshape(3,8,32,-1).mean(1).reshape(96,-1)
        for metric,val in [('trajectory',delta[:,[0,7,8]].mean(1)),('render',delta[:,1])]:
            print('transfer minus',k,metric,val.mean(),np.quantile(val[boot].mean(1),[.025,.975]))
    choices = np.load(out/'choices.npz')
    for case in range(8):
        mask = data['case']==case
        print(CASES[case],'P/G accept rate',*[np.mean(STEPS[choices[k][mask]]>0,0).round(3)
              for k in ['observed','clean','transfer']])


if __name__=='__main__':
    evaluate(Path(sys.argv[1]))
