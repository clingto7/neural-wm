"""Only the estimated parameters, candidates and observable features enter inference."""
import torch as t
from worlds import np,sys,Path
from teach import mix,STEPS
t.set_num_threads(2)


def train(x,loss,seed):
    t.manual_seed(seed)
    mean,std = x.mean(0),x.std(0).clamp_min(1.e-7)
    a = ((x-mean)/std).clamp(-5,5)
    net = t.nn.Sequential(t.nn.Linear(x.size(1),64),t.nn.ReLU(),t.nn.Linear(64,9))
    opt = t.optim.AdamW(net.parameters(),lr=.002)
    regret = loss-loss.amin(1,keepdim=True)
    target = (-regret/(.10*regret.amax(1,keepdim=True)+1e-8)).softmax(1)
    w = t.log1p(regret.amax(1)*1e6)
    for _ in range(48):
        for i in t.randperm(len(x)).split(64):
            opt.zero_grad()
            ce = -(net(a[i]).log_softmax(1)*target[i]).sum(1)
            (ce*w[i]).mean().backward()
            opt.step()
    return mean,std,net.state_dict()


@t.no_grad()
def predict(states,x):
    probs = []
    for mean,std,weights in states:
        net = t.nn.Sequential(t.nn.Linear(x.size(1),64),t.nn.ReLU(),t.nn.Linear(64,9))
        net.load_state_dict(weights)
        probs.append(net(((x-mean)/std).clamp(-5,5)).softmax(1))
    return t.stack(probs).mean(0).argmax(-1).numpy()


def decide(states,p,c,x):
    options = dict(keep=(p,0),physics=(c[:,0],1),uncorrected=(c[:,1],2),
                   joint=(c[:,2],3),half=(mix(p,c[:,2],.5,.5),4),
                   visual=(c[:,3],0),camera=(c[:,4],0))
    idx = {}
    for key,models in states.items():
        idx[key] = predict(models,t.Tensor(x))
        f,g = STEPS[idx[key]].T
        options[key] = (mix(p,c[:,2],f,g),np.where(f==0,0,np.where(f==1,3,4)))
    return {name:np.broadcast_to(z,(len(p),)) for name,(_,z) in options.items()},options,idx


def main(out):
    x = t.Tensor(np.load(out/'train-features.npz')['x'])
    costs = np.load(out/'labels.npz')
    states = {}
    for name in costs.files:
        assert np.isfinite(costs[name]).all()
        states[name] = [train(x,t.Tensor(costs[name]),s) for s in [11,22,33]]
    t.save(states,out/'models.pt')
    d = np.load(out/'test-features.npz')
    replay,options,idx = decide(states,d['p'],d['c'],d['x'])
    np.savez(out/'decisions.npz',**{k:v[0] for k,v in options.items()})
    np.savez(out/'indices.npz',**replay)
    np.savez(out/'choices.npz',**idx)
    for k,i in idx.items():
        print(k,np.bincount(i,minlength=9))


if __name__=='__main__':
    main(Path(sys.argv[1]))
