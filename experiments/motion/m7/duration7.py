"""Fresh worlds, full joint optimizer, same schedule through 18,36,72 steps.
Oracle exposure and offset only in the explicitly marked diagnostic control."""
from scene7 import Path,sys,t,np,worlds,observe,score,CASES
from fit7 import optimize


def main(out):
    stats = {}
    for case,known in [(1,False),(3,False),(1,True),(4,False),(5,False),(6,False)]:
        key = CASES[case] if not known else 'oracle_camera'
        rows = []
        for k in range(6):
            p,y,yaw,modes,stripe = worlds(19000+k,16,case)
            obs = observe(y,yaw,modes,stripe)
            if known:
                p[:,:2] = y[:,:2]
            snaps = []
            optimize(p,yaw,modes,obs,t.zeros(16,dtype=t.long),steps=72,
                     freeze_camera=known,snapshots=snaps)
            rows.append(t.stack([score(w,y,yaw,modes) for w in snaps],1))
        stats[key] = t.cat(rows).numpy()
        print(key,stats[key].mean(0).round(4),flush=True)
    ids = np.random.default_rng(42).integers(96,size=(4000,96))
    for k in ['two_fixed','oracle_camera','two_free']:
        delta = stats[k][:,:,0]-stats['two'][:,:,0]
        print(k,'vs two',delta.mean(0),np.quantile(delta[ids].mean(1),[.025,.975],axis=0))
    np.savez(out/'duration.npz',**stats)


if __name__=='__main__':
    main(Path(sys.argv[1]))
