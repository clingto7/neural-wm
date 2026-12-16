"""Frozen decisions first, then offline scoring. Held action 0.78 m/s."""
from pathlib import Path
import sys
import torch as t
from worlds import generate,proposals,render,centers,NAMES
from learn import choose,predict


def decisions(out,inputs):
    prior,start,v,obs = inputs
    params,x = proposals(*inputs)
    preds = {name:params[:,i] for i,name in enumerate(NAMES)}
    rgb = t.stack([(render(p,start,v)-obs).square().mean((1,2,3))
                   for p in params.unbind(1)],1)
    preds['min_rgb'] = params[t.arange(len(x)),rgb.argmin(1)]
    for n in (192,768,1536):
        votes = []
        for seed in (11,22,33):
            state = t.load(out/f'model-{n}-{seed}.pt',weights_only=True)
            probs = predict(state,x)
            votes.append(probs)
            preds[f'{n}-{seed}'] = choose(params,probs.argmax(-1))
        idx = t.stack(votes).mean(0).argmax(-1)
        preds[f'vote{n}'] = choose(params,idx)
    preds['fixed'] = choose(params,state['static'].expand(len(x),2,3))
    return preds,idx


def score(p,prior,true,start):
    held = t.full((len(p),),.78)
    diff = centers(p,start,held)-centers(true,start,held)
    rmse = diff.square().mean((1,2)).sqrt()/2
    e = (p-true).abs()
    unchanged = prior[:,:,0]==true[:,:,0]
    damage = ((e[:,:,0]>.003)&unchanged).sum()/unchanged.sum()
    missed = ((p[:,:,0]==prior[:,:,0])&~unchanged).sum()/(~unchanged).sum()
    return rmse, t.stack([rmse.mean(),rmse.quantile(.9),100*damage,100*missed,
                          e[:,:,1].mean(),e[:,:,2:].mean()])


def run(out,moving):
    rows = []
    for i in range(6):
        inputs,meta = generate(64,(300 if moving else 200)+i,moving)
        pred,idx = decisions(out,inputs)
        rows.append((pred,idx,meta,inputs[1]))
    pred = {k:t.cat([r[0][k] for r in rows]) for k in rows[0][0]}
    idx,true,stripe,start = [t.cat(v) for v in zip(*[(r[1],r[2][0],r[2][1],r[3]) for r in rows])]
    assert all(t.isfinite(v).all() for v in pred.values())
    print('moving',moving,'worlds',len(true),'stripe',stripe.sum().item())
    print('choices by group',t.nn.functional.one_hot(idx,4).float().mean((0,1)))
    print('name mean_cm p90_cm damage_pct missed_pct radius_px color_mae')
    errors = {}
    for name,p in pred.items():
        errors[name],metrics = score(p,pred['keep'],true,start)
        print(name,*[round(float(z),4) for z in metrics])
    gen = t.Generator().manual_seed(7)
    sample = t.randint(len(true),(2000,len(true)),generator=gen)
    for k in ['rgb','split','robust','fixed','vote192']:
        d = errors['vote1536']-errors[k]
        ci = d[sample].mean(1).quantile(t.tensor([.025,.975]))
        print('delta vs',k,round(float(d.mean()),3),'95% paired bootstrap',ci)
    if not moving:
        for k in ['rgb','split','robust','vote1536']:
            print(k,'no stripe / stripe',*[round(float(errors[k][s].mean()),3) for s in (~stripe,stripe)])
    return dict(predictions=pred,choices=idx,rmse_cm=errors)


if __name__=='__main__':
    out = Path(sys.argv[1])
    for moving in [False,True]:
        t.save(run(out,moving),out/('moving.pt' if moving else 'static.pt'))
