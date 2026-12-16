"""Frozen M2b, three passive demonstrations with independently sampled nuisance.
Reset pose, retain all fitted groups. Hold out 0.78 m/s and a second 1.08 m/s
action. No optimizer state, labels or replay passed across demonstrations.
"""
from pathlib import Path
import sys
import torch as t
from worlds import generate,render,centers
from gate import options


def observe(true,start,seed):
    rng = t.Generator().manual_seed(seed)
    n = len(true)
    def rand(*shape):
        return t.rand(n,*shape,generator=rng)
    v = 1.32+.28*rand()
    dx = (rand()-.5)*20*(rand()<.55)
    gain = 1-.36*rand()*(rand()<.55)
    rgb = render(true,start,v,dx[:,None,None,None])*gain[:,None,None,None]
    from worlds import X,TIME
    mid = 95+195*rand(1,1)+(TIME[:,None]-.5)*t.where(rand(1,1)<.5,-180.,180.)
    mask = (X-mid).abs()<(15+25*rand(1,1))
    return v,t.where(mask[...,None],.15+.65*rand(1,1,3),rgb)


def update(prior,start,v,obs,rule,state,model):
    p,x,_,_ = options((prior,start,v,obs))
    if rule=='robust':
        return p
    if rule=='threshold':
        accept = x[:,:,3]*.04 > state['cut']
    else:
        accept = model(((x-state['mean'])/state['std']).clamp(-6,6)).squeeze(-1)>0
    p[:,:,0] = t.where(accept,p[:,:,0],prior[:,:,0])
    return p


def main(out):
    state = t.load(out/'gate.pt',weights_only=True)
    model = t.nn.Sequential(t.nn.Linear(len(state['mean']),32),t.nn.ReLU(),t.nn.Linear(32,1))
    model.load_state_dict(state['weights'])
    for small in (False,True):
        (prior,start,_,_),(true,*_) = generate(384,700+int(small),True,small)
        clips = [observe(true,start,800+int(small)*10+i) for i in range(3)]
        print('small',small,'step mean_cm@0.78 mean_cm@1.08 regression_over_1cm_pct@0.78')
        for rule in ['robust','threshold','learned','latest_learned']:
            p = prior
            history = [p]
            for v,obs in clips:
                p = update(prior if rule=='latest_learned' else p,start,v,obs,rule,state,model)
                history.append(p)
            # Scores cannot influence updates.
            prev = None
            for i,p in enumerate(history):
                scores = []
                for speed in [.78,1.08]:
                    v = t.full((len(prior),),speed)
                    d = centers(p,start,v)-centers(true,start,v)
                    scores.append(d.square().mean((1,2)).sqrt()/2)
                worse = ((scores[0]-prev)>1).float().mean()*100 if i else t.tensor(0.)
                print(rule,i,*[round(float(z),4) for z in [scores[0].mean(),scores[1].mean(),worse]])
                prev = scores[0]


if __name__=='__main__':
    main(Path(sys.argv[1]))
