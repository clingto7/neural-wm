"""Offline supervision from paired clean replays in training worlds only."""
from pathlib import Path
import sys
import torch as t
from worlds import generate,proposals,render,expand,NAMES,GROUPS

t.set_num_threads(3)


def choose(params,idx):
    return params.gather(1,expand(idx).long()[:,None]).squeeze(1)


def labels(params,start,v,clean):
    # For each object and group vary just that group against the same prior.
    # No oracle parameters used to decide the label. Ties favor no update.
    scores = []
    for obj in range(2):
        groups = []
        for g in range(3):
            values = []
            for k in range(len(NAMES)):
                idx = t.zeros(len(params),2,3,dtype=t.long)
                idx[:,obj,g] = k
                y = render(choose(params,idx),start,v)
                values.append((y-clean).square().mean((1,2,3)))
            groups.append(t.stack(values,1))
        scores.append(t.stack(groups,1))
    costs = t.stack(scores,1)
    return costs.argmin(-1),costs


def net(width):
    return t.nn.Sequential(t.nn.Linear(width,96),t.nn.ReLU(),t.nn.Linear(96,48),
                           t.nn.ReLU(),t.nn.Linear(48,24))


def train(x,y,seed):
    t.manual_seed(seed)
    mean,std = x.mean(0),x.std(0).clamp_min(1e-6)
    x = ((x-mean)/std).clamp(-6,6)
    model = net(x.shape[1])
    opt = t.optim.AdamW(model.parameters(),lr=.002)
    for _ in range(32):
        for i in t.randperm(len(x)).split(64):
            loss = t.nn.functional.cross_entropy(model(x[i]).reshape(-1,4),y[i].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return dict(mean=mean,std=std,weights=model.state_dict(),seed=seed,worlds=len(x))


@t.no_grad()
def predict(state,x):
    model = net(x.shape[1])
    model.load_state_dict(state['weights'])
    return model(((x-state['mean'])/state['std']).clamp(-6,6)).view(-1,2,3,4).softmax(-1)


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    chunks = []
    for seed in range(100,124):
        inputs,(world,*_) = generate(64,seed)
        prior,start,v,obs = inputs
        p,x = proposals(*inputs)
        # Only the synthetic data generator sees world. Same training action.
        y,c = labels(p,start,v,render(world,start,v))
        chunks.append((x,y,c))
    x,y,c = [t.cat(z) for z in zip(*chunks)]
    print('training',x.shape,'label fractions',t.nn.functional.one_hot(y,4).float().mean((0,1)))
    for n in [192,768,1536]:
        for seed in [11,22,33]:
            state = train(x[:n],y[:n],seed)
            state['static'] = c[:n].mean((0,1)).argmin(-1)
            t.save(state,out/f'model-{n}-{seed}.pt')
        print(n,'fixed group choices',state['static'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
