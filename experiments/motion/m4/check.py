from policy import *
out = Path(sys.argv[1])
states = t.load(out/'models.pt',weights_only=True)
M = states[0]['mixed']
assert len(states[1])==16 and len(states[2])==16
for k in (3,5):
    q = read(out,'test'+str(k))
    assert set(q)=={'p','proposal','x','sens'}
    assert t.equal(q['p'],read(out,'localR')['p'])
    assert not t.isin(q['p'][:,0],read(out,'globalR')['p'][:,0]).any()
    w = read(out,'weights'+str(k))
    t.testing.assert_close(apply(M,q['x']),w['mixed'])
    t.testing.assert_close(apply(M,q['x'].flip(1)),w['mixed'].flip(1))
    print(k,'nonzero proposals',((q['p']-q['proposal']).abs()>1e-8).sum(0))
for mode in ('globalF','globalR','localF','localR'):
    d = read(out,mode)
    print(mode,'positive labels', (d['gain']>0).float().mean(0))
print('PASS: independent anchor sets, candidate replay, row permutation')
