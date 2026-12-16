"""Fresh RGB-only horizontal registration diagnostic. Single impulse, M5 frozen."""
from experiment import (np,sys,Path,torch,j,ACTIONS,HELD,anchors,pair,roll,observe,
                        proposal,apply,render)


def shift(img,dx):
    u = np.clip(np.arange(img.shape[3])-np.asarray(dx)[:,None],0,img.shape[3]-1)
    i = u.astype(int)
    def take(k):
        return np.take_along_axis(img,k[:,None,None,:,None],axis=3)
    return take(i)+(u-i)[:,None,None,:,None]*(take(np.minimum(i+1,img.shape[3]-1))-take(i))


def register(obs,base):
    # Column median removes the static background and vertical bars in frame zero.
    def contrast(x):
        return np.linalg.norm(x-np.median(x,axis=1,keepdims=True),axis=-1)
    target = contrast(obs[:,0])
    grid = np.arange(-1.5,1.51,.1)
    scores = []
    for dx in grid:
        tpl = contrast(shift(base,np.full(len(obs),dx))[:,0])
        scores.append((tpl*target).sum((1,2))/(np.sqrt((tpl**2).sum((1,2))*(target**2).sum((1,2)))+1e-10))
    best = np.where(np.max(scores,axis=0)>.5,grid[np.argmax(scores,axis=0)],0.)
    return shift(obs,-best),best


def main(out):
    state = torch.load(out/'m5.pt',weights_only=True,map_location='cpu')
    a,h = j.array(ACTIONS[2]),j.array(HELD[2])
    rows = []
    for seed in range(8900,8904):
        anchor = anchors(seed,16)
        p,target,(_,_,angle,color,est,_) = pair(anchor,seed+10000,5)
        noise = pair(anchor,seed+22000,5)[2][-1]
        obs = np.asarray(observe(roll(target,a),angle,color,noise))
        base = np.asarray(render(roll(p,a)[:,:1],angle,est))
        aligned,dx = register(obs,base)
        estimates = [p]
        for video in [obs,aligned]:
            u,x,_ = proposal(p,angle,est,(a,j.asarray(video)))
            w = j.asarray(apply(state,torch.tensor(np.asarray(x),dtype=torch.float32)).numpy())
            estimates.append(p+w*(u-p))
        # Evaluation only.
        ref = roll(target,h)[:,:,:3]
        metrics = [abs(noise[:,1]),abs(noise[:,1]-dx)]
        for pars in estimates:
            diff = roll(pars,h)[:,:,:3]-ref
            metrics.extend([1000*abs(pars[:,4]-target[:,4]),
                            100*j.sqrt((diff**2).sum(-1).mean(1))])
        rows.append(np.stack(metrics))
    data = np.concatenate(rows,1)
    print('shift before/after px, mass g and impulse cm for prior/raw/aligned')
    print(data.mean(1))
    idx = np.random.default_rng(42).integers(64,size=(4000,64))
    for delta in [data[6]-data[4],data[7]-data[5]]:
        print(delta.mean(),np.quantile(delta[idx].mean(1),[.025,.975]))
    np.save(out/'alignment.npy',data)


if __name__=='__main__':
    main(Path(sys.argv[1]))
