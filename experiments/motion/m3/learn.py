"""Fit on training RGB costs only. Selection modes [keep, b, mu, both]."""
import sys
from pathlib import Path
import numpy as np
import torch as t
t.set_num_threads(2)


def data(path):
    with np.load(path) as a:
        return {k:t.from_numpy(a[k]).float() for k in a.files}


def model(width):
    return t.nn.Sequential(t.nn.Linear(width,48),t.nn.ReLU(),t.nn.Linear(48,4))


def train(x,cost,seed):
    t.manual_seed(seed)
    mean,std = x.mean(0),x.std(0).clamp_min(1e-10)
    norm = ((x-mean)/std).clamp(-5,5)
    net = model(x.size(1))
    optim = t.optim.AdamW(net.parameters(),lr=.003)
    # Soft preference over alternatives, weighted down when near ties.
    regret = cost-cost.amin(1,keepdim=True)
    target = (-regret/(.15*regret.amax(1,keepdim=True)+1e-7)).softmax(1)
    w = t.log1p(1e6*regret.amax(1))
    for _ in range(40):
        for i in t.randperm(len(x)).split(64):
            loss = -(net(norm[i]).log_softmax(1)*target[i]).sum(1)
            optim.zero_grad()
            (loss*w[i]).mean().backward()
            optim.step()
    return mean,std,net.state_dict()


def rule(x,b,m):
    return (x[:,4].abs()>b).long()+2*(x[:,5].abs()>m).long()


def fit(out):
    d = data(out/'train.npz')
    x = d['x']
    assert x.shape==(768,95)
    states = {}
    for key in ['noisy','clean','future']:
        states[key] = [train(x,d[key],seed) for seed in [11,22,33]]
        print(key,'labels',d[key].argmin(1).bincount(minlength=4))
    # Fixed thresholds determined exclusively from training replay costs.
    best = min((float(d['clean'][t.arange(len(x)),rule(x,b,m)].mean()),b,m)
               for b in range(24) for m in np.arange(14)*.001)
    states['threshold'] = (best[1],float(best[2]))
    print('threshold',states['threshold'])
    t.save(states,out/'models.pt')


@t.no_grad()
def decide(states,x):
    preds = {name:t.full((len(x),),i) for i,name in enumerate(['keep','b','mu','both'])}
    preds['threshold'] = rule(x,*states['threshold'])
    # Four blocks of 20 image statistics. Final five entries are temporal
    # windows of squared RGB-channel-averaged absolute errors.
    preds['observed'] = (x[:,15:].reshape(-1,4,20)[:,:,15:]@t.tensor([7.,5.,7.,6.,6.])).argmin(1)
    for key in ['noisy','clean','future']:
        votes = []
        for mean,std,weights in states[key]:
            net = model(x.size(1))
            net.load_state_dict(weights)
            votes.append(net(((x-mean)/std).clamp(-5,5)).softmax(1))
        preds[key] = t.stack(votes).mean(0).argmax(1)
    return preds


def score(out):
    d = data(out/'test.npz')
    preds = decide(t.load(out/'models.pt',weights_only=True),d['x'])
    e = d['cm']
    groups = [((d['moving']==m)&(d['small']==s)) for m,s in [(0,0),(0,1),(1,0),(1,1)]]
    print('mean_cm p90_cm regression>1cm_pct static_big static_small moving_big moving_small counts')
    errors = {}
    for name,i in preds.items():
        z = errors[name] = e[t.arange(len(i)),i]
        metrics = [z.mean(),z.quantile(.9),100*((z-e[:,0])>1).float().mean()]+[z[g].mean() for g in groups]
        print(name,*[round(float(a),4) for a in metrics],i.bincount(minlength=4).tolist())
    print('offline best available',float(e.min(1).values.mean()))
    idx = t.randint(len(e),(2000,len(e)),generator=t.Generator().manual_seed(7))
    for a,b in [('clean','both'),('clean','threshold'),('future','clean'),('future','both'),('future','threshold')]:
        diff = errors[a]-errors[b]
        print(a,b,'delta, paired bootstrap',round(float(diff.mean()),4),diff[idx].mean(1).quantile(t.tensor([.025,.975])))
    t.save(preds,out/'decisions.pt')


if __name__=='__main__':
    out = Path(sys.argv[1])
    fit(out)
    score(out)
