"""Sequentially update classifier weights after each batch of second demos.
Fixed normalization from first 192 worlds. No replay of earlier training data.
No test input or held-action labels until all snapshots are frozen.
"""
import sys
from pathlib import Path
import torch as t
from learn import data,model


def stream(d,seed):
    t.manual_seed(seed)
    x = d['x']
    mean,std = x[:192].mean(0),x[:192].std(0).clamp_min(1e-10)
    norm = ((x-mean)/std).clamp(-5,5)
    net = model(x.size(1))
    optim = t.optim.AdamW(net.parameters(),lr=.003)
    states = []
    for start in range(0,len(x),192):
        costs = d['future'][start:start+192]
        regret = costs-costs.amin(1,keepdim=True)
        target = (-regret/(.15*regret.amax(1,keepdim=True)+1e-7)).softmax(1)
        w = t.log1p(1e6*regret.amax(1))
        for _ in range(16):
            for i in t.randperm(len(costs)).split(64):
                loss = -(net(norm[start+i]).log_softmax(1)*target[i]).sum(1)
                optim.zero_grad()
                (loss*w[i]).mean().backward()
                optim.step()
        states.append((mean,std,{k:v.clone() for k,v in net.state_dict().items()}))
    return states


if __name__=='__main__':
    out = Path(sys.argv[1])
    d = data(out/'train.npz')
    all_states = [stream(d,s) for s in (11,22,33)]
    t.save(all_states,out/'stream.pt')
    test = data(out/'test.npz')
    x = test['x']
    with t.no_grad():
        for k,states in enumerate(zip(*all_states)):
            votes = []
            for mean,std,weights in states:
                net = model(x.size(1))
                net.load_state_dict(weights)
                votes.append(net(((x-mean)/std).clamp(-5,5)).softmax(1))
            pred = t.stack(votes).mean(0).argmax(1)
            err = test['cm'][t.arange(len(x)),pred]
            print(192*(k+1),float(err.mean()),float(err.quantile(.9)),pred.bincount(minlength=4))
