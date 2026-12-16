"""M2b: learn per-object value of adopting a robust friction update.
Mixed training perturbations. No oracle parameter is used as a model feature
or a label. A second clean exposure of the same training action supplies
the counterfactual RGB gain. Test inference only needs one noisy exposure.
"""
import sys
from pathlib import Path
import torch as t
from worlds import generate,render,correct,fit
from evaluate import score


def options(inputs):
    prior,start,v,obs = inputs
    ref,gain,offset = correct(obs,prior,start,v)
    robust = fit(prior,start,v,ref,'robust')
    rows, alternatives = [],[]
    for i in range(2):
        change = robust[:,:,0]-prior[:,:,0]
        other = robust.clone()
        other[:,i,0] = prior[:,i,0]
        old,new = render(other,start,v),render(robust,start,v)
        features = [gain,offset/10,change[:,i]/.04,change[:,i].abs()/.04,
                    change[:,1-i].abs()/.04,prior[:,i,0]*10,robust[:,i,0]*10]
        for target in (ref,obs):
            diff = (new-old).abs().mean(-1)
            for image in (old,new):
                err = (image-target).abs().mean(-1)
                for val in [err,(err*diff),diff]:
                    features.extend(val.reshape(len(v),4,-1).mean(-1).unbind(1))
        rows.append(t.stack(features,1))
        alternatives.append(old)
    return robust,t.stack(rows,1),t.stack(alternatives,1),new


def train_gate():
    data = []
    for k in range(24):
        inputs,(world,*_) = generate(64,500+k,bool(k%2),bool((k//2)%2))
        prior,start,v,_ = inputs
        p,x,old,new = options(inputs)
        clean = render(world,start,v)
        gain = (old-clean[:,None]).square().mean((2,3,4))-(new-clean).square().mean((1,2,3))[:,None]
        data.append((x.flatten(0,1),gain.flatten()))
    x,y = [t.cat(z) for z in zip(*data)]
    grid = t.arange(31)*.001
    cut = grid[((x[:,3,None]*.04>grid)*y[:,None]).mean(0).argmax()]
    mean,std = x.mean(0),x.std(0).clamp_min(1e-6)
    x = ((x-mean)/std).clamp(-6,6)
    t.manual_seed(71)
    model = t.nn.Sequential(t.nn.Linear(x.size(1),32),t.nn.ReLU(),t.nn.Linear(32,1))
    optim = t.optim.AdamW(model.parameters(),lr=.004)
    for _ in range(40):
        for i in t.randperm(len(x)).split(128):
            pred = model(x[i]).flatten()
            # Log weighting distinguishes substantial gains from near ties.
            loss = t.nn.functional.binary_cross_entropy_with_logits(
                pred,(y[i]>0).float(),weight=t.log1p(y[i].abs()*1e5))
            optim.zero_grad()
            loss.backward()
            optim.step()
    return model,mean,std,cut


def main(out):
    model,mean,std,cut = train_gate()
    print('threshold',float(cut),'mean_cm p90_cm damage_pct missed_pct')
    t.save(dict(weights=model.state_dict(),mean=mean,std=std,cut=cut),out/'gate.pt')
    for k in range(4):
        inputs,(true,*_) = generate(512,600+k,bool(k//2),bool(k%2))
        prior,start,_,_ = inputs
        p,x,_,_ = options(inputs)
        accept = model(((x-mean)/std).clamp(-6,6)).squeeze(-1)>0
        rules = dict(keep=t.zeros_like(accept),robust=t.ones_like(accept),
                     threshold=x[:,:,3]*.04>cut,learned=accept)
        print('seed',600+k,'small',bool(k%2),'moving',bool(k//2))
        errors = {}
        for name,rule in rules.items():
            result = p.clone()
            result[:,:,0] = t.where(rule,p[:,:,0],prior[:,:,0])
            errors[name],metrics = score(result,prior,true,start)
            print(name,*[round(float(a),4) for a in metrics[:4]])
        idx = t.randint(512,(2000,512),generator=t.Generator().manual_seed(7))
        for name in ['robust','threshold']:
            d = errors['learned']-errors[name]
            print('delta vs',name,round(float(d.mean()),4),d[idx].mean(1).quantile(t.tensor([.025,.975])))


if __name__=='__main__':
    main(Path(sys.argv[1]))
