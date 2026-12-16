"""Fresh diagnostic worlds, single impulse from original prior. No refitting."""
from experiment import (np,sys,Path,torch,j,ACTIONS,anchors,pair,roll,observe,
                        proposal,apply)


def run(out):
    state = torch.load(out/'m5.pt',weights_only=True,map_location='cpu')
    modes = ['raw','aligned','visible','both','ideal']
    rows = []
    for seed in range(7800,7804):
        anchor = anchors(seed,16)
        p,target,(_,_,angle,color,est,_) = pair(anchor,seed+10000,5)
        noise = pair(anchor,seed+22000,5)[2][-1]
        a = j.array(ACTIONS[2])
        q = roll(target,a)
        estimates = [p[:,4]]
        for mode in modes:
            n = noise
            if mode in ['aligned','both','ideal']:
                n = n.at[:,1].set(0.)
            if mode in ['visible','both','ideal']:
                n = n.at[:,4].set(0.)
            obs = observe(q,angle,color,n)
            # ideal additionally matches the color; diagnostic only
            u,x,_ = proposal(p,angle,color if mode=='ideal' else est,(a,obs))
            w = j.asarray(apply(state,torch.tensor(np.asarray(x),dtype=torch.float32)).numpy())
            estimates.append((p+w*(u-p))[:,4])
        rows.append(np.asarray(j.stack(estimates)-target[:,4]))
    e = 1000*np.abs(np.concatenate(rows,axis=1))
    np.save(out/'mass_noise_g.npy',e)
    print(['initial']+modes)
    for mask in [np.ones(64,bool),e[0]==0,e[0]!=0]:
        print(mask.sum(),e[:,mask].mean(1).round(3))
    idx = np.random.default_rng(42).integers(64,size=(4000,64))
    for k in [2,3,4,5]:
        d = e[k]-e[1]
        print(modes[k-1],d.mean(),np.quantile(d[idx].mean(1),[.025,.975]))


if __name__=='__main__':
    run(Path(sys.argv[1]))
