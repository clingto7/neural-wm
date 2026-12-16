"""Fit policies using only synthetic feedback action RGB. Freeze before testing."""
from scene7 import (t,np,Path,sys,time,image,observe,worlds,score,FEEDBACK,CASES)
from fit7 import candidates,SCHEDULES

def labels(batch,z):
    p,y,yaw,modes,_ = batch
    def rgb(a):
        params = a.clone()
        params[:,:2] = t.tensor([0.,1.])
        return image(params,yaw-.38,modes,FEEDBACK)
    ref = rgb(y)
    return t.stack([(rgb(choice)-ref).square().mean((1,2,3,4)) for choice in z.unbind(1)],1)


def model():
    return t.nn.Sequential(t.nn.Linear(80,48),t.nn.ReLU(),t.nn.Linear(48,4))


def train(x,y,seed):
    t.manual_seed(seed)
    mean,std = x.mean(0),x.std(0).clamp_min(1.e-6)
    x = ((x-mean)/std).clamp(-5,5)
    net = model()
    opt = t.optim.AdamW(net.parameters(),lr=.002)
    regret = y-y.amin(1,keepdim=True)
    target = (-regret/(.13*regret.amax(1,keepdim=True)+1e-8)).softmax(1)
    w = t.log1p(regret.amax(1)*1e5)
    for _ in range(48):
        for i in t.randperm(len(x)).split(64):
            opt.zero_grad()
            ce = -(net(x[i]).log_softmax(1)*target[i]).sum(1)
            (w[i]*ce).mean().backward()
            opt.step()
    return mean,std,net.state_dict()


@t.no_grad()
def select(states,f):
    votes = []
    for mean,std,weights in states:
        m = model()
        m.load_state_dict(weights)
        votes.append(m(((f-mean)/std).clamp(-5,5)).softmax(-1))
    return t.stack(votes).mean(0).argmax(-1)


def main(out):
    start = time.time()
    data = []
    for k in range(32):
        batch = worlds(17000+k,16,(t.arange(16)+k)%len(CASES))
        z,f = candidates(batch)
        data.append((f,labels(batch,z)))
    x,y = [t.cat(v) for v in zip(*data)]
    assert t.isfinite(x).all() and t.isfinite(y).all()
    states = [train(x,y,s) for s in (11,22,33)]
    print('training seconds',time.time()-start,'labels',y.argmin(1).bincount(minlength=4))
    t.save(states,out/'order.pt')
    metrics = {}
    choices = {}
    estimates = {}
    for case,name in enumerate(CASES):
        rows,idx,final = [],[],[]
        for k in range(8):
            batch = worlds(18000+k,16,case)
            p,y,yaw,modes,_ = batch
            z,f = candidates(batch)
            pick = select(states,f)
            ix = t.arange(len(p))
            # Hidden parameter/trajectory targets first used after the choice.
            rows.append(t.stack([score(w,y,yaw,modes) for w in [p,*z.unbind(1),z[ix,pick]]],1))
            idx.append(pick)
            final.append(z)
        metrics[name] = t.cat(rows).numpy()
        choices[name] = t.cat(idx).numpy()
        estimates[name] = t.cat(final).numpy()
        print(name,round(time.time()-start,1),'choice',np.bincount(choices[name],minlength=4))
        print(metrics[name].mean(0).round(4))
    np.savez(out/'metrics.npz',**metrics)
    np.savez(out/'choices.npz',**choices)
    np.savez(out/'estimates.npz',**estimates)


if __name__=='__main__':
    main(Path(sys.argv[1]))
