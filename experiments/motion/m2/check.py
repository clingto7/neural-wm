"""Contract checks plus deterministic replay of one evaluation batch."""
from pathlib import Path
import sys
import torch as t
from worlds import generate,render,centers,proposals
from learn import labels,choose
from evaluate import decisions


def check(out):
    inputs,(true,*_) = generate(64,200)
    prior,start,v,obs = inputs
    assert (centers(prior,start,v)[:,:,0]==start).all()
    assert render(prior,start,v).shape==(64,16,80,3)
    p,x = proposals(*inputs)
    assert x.isfinite().all() and not x.requires_grad
    for i in range(4):
        assert t.equal(choose(p,t.full((64,2,3),i)),p[:,i])
    # Isolate one counterfactual and ensure the replay reward chooses it.
    p = prior[:,None].repeat(1,4,1,1)
    p[:,2,0,0] += .01
    y,_ = labels(p,start,v,render(p[:,2],start,v))
    assert (y[:,0,0]==2).all() and (y[:,1]==0).all()
    pred,idx = decisions(out,inputs)
    saved = t.load(out/'static.pt',weights_only=True)
    assert t.equal(idx,saved['choices'][:64])
    for name,value in pred.items():
        t.testing.assert_close(value,saved['predictions'][name][:64])
    print('PASS: geometry, candidate routing, label isolation, replay')


if __name__=='__main__':
    check(Path(sys.argv[1]))
