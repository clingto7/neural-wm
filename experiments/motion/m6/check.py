from worlds import np,sys,Path,HELD,INPUT,FEEDBACK,B
from learn_m6 import decide,t
from teach import simulate,reset
out = Path(sys.argv[1])
d = np.load(out/'test-features.npz')
assert not {'q','y'} & set(d.files)
assert set(range(12000,12008)).isdisjoint(range(13000,13003))
assert INPUT != FEEDBACK and not {INPUT,FEEDBACK} & set(HELD)
assert all((d['case']==i).sum()==96 for i in range(8))
states = t.load(out/'models.pt',weights_only=True,map_location='cpu')
r,opt,idx = decide(states,d['p'],d['c'],d['x'])
saved = np.load(out/'decisions.npz')
for key,(p,_) in opt.items():
    np.testing.assert_array_equal(p,saved[key])
    assert np.isfinite(p).all()
    np.testing.assert_allclose(reset(p)[:,10:],np.tile([0.,1.],(len(p),1)))
for i in range(3):
    bank = np.load(out/f'replay{i}.npy')
    for key in opt:
        a = bank[r[key][:B],np.arange(B)]
        b = simulate(saved[key][:B],HELD[i])
        np.testing.assert_allclose(a,b,atol=1e-8)
print('PASS: split, deterministic decisions, nuisance reset and first-batch trajectory lookup')
