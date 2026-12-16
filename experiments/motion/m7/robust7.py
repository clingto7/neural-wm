"""Fresh anchors, no supplied masks at fit time. Paired loss comparison."""
from scene7 import Path,sys,t,np,worlds,observe,score,X,Y,T
from fit7 import optimize


def main(out):
    stats = {}
    for case in ('clear','stripe','patch'):
        rows = []
        for k in range(6):
            p,y,yaw,modes,noise = worlds(20000+k,16,6 if case=='stripe' else 3)
            obs = observe(y,yaw,modes,noise)
            if case=='patch':
                u = noise[:,0,None]+noise[:,1,None]*(T-.25)
                v = 5+9*T
                block = ((X-u[:,:,None,None]).abs()<3)&((Y-v[:,None,None]).abs()<3)
                obs = t.where(block[...,None],noise[:,2,None,None,None,None],obs)
            results = []
            for robust in [False,True]:
                snaps = []
                optimize(p,yaw,modes,obs,t.zeros(16,dtype=t.long),steps=72,
                         snapshots=snaps,robust=robust)
                results.append(t.stack([score(w,y,yaw,modes) for w in snaps],1))
            rows.append(t.stack(results,1))
        z = stats[case] = t.cat(rows).numpy()
        idx = np.random.default_rng(42).integers(96,size=(4000,96))
        delta = z[:,1,-1,0]-z[:,0,-1,0]
        print(case,z.mean(0).round(4),'72 step change',delta.mean(),np.quantile(delta[idx].mean(1),[.025,.975]))
    np.savez(out/'robust.npz',**stats)


if __name__=='__main__':
    main(Path(sys.argv[1]))
