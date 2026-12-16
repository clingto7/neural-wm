"""Offline teachers: score same candidates by one of three RGB comparisons."""
from worlds import np,sys,Path,roll,j,jax,B,INPUT,FEEDBACK
from attribution import STEPS,image,measured
import time


def simulate(p,action):
    # Collapse duplicates (e.g. geometry-only changes).
    u,inv = np.unique(p[:,:5],axis=0,return_inverse=True)
    arr = np.pad(u,((0,(-len(u))%B),(0,0)),mode='edge')
    return np.concatenate([np.asarray(roll(j.asarray(a),j.array(action)))
                           for a in np.split(arr,len(arr)//B)])[inv]


def reset(p):
    z = p.copy()
    z[:,10:] = [0.,1.]
    return z


def mix(p,c,f,g):
    z = c.copy()
    z[:,:5] = p[:,:5]+np.asarray(f).reshape(-1,1)*(c[:,:5]-p[:,:5])
    z[:,5:10] = p[:,5:10]+np.asarray(g).reshape(-1,1)*(c[:,5:10]-p[:,5:10])
    return z


@jax.jit
def scores(y,tq,p,q,angle,tex,noise):
    noisy = measured(y,tq,angle,tex,noise)
    clean = image(y,tq,angle,tex)
    pred = image(p,q,angle,tex)
    return j.stack([((pred-ref)**2).mean((1,2,3,4)) for ref in (noisy,clean)],1)


def labels(d):
    p,c,y = d['p'],d['c'][:,2],d['y']
    x = d['x']
    costs = []
    for action in (INPUT,FEEDBACK):
        alt = action==FEEDBACK
        ref = reset(y) if alt else y
        angle = d['angle']+(.48 if alt else 0.)
        tq = simulate(y,action) if alt else d['q']
        poses = {}
        values = []
        for f,g in STEPS:
            z = mix(p,c,f,g)
            if f not in poses:
                poses[f] = simulate(z,action)
            if alt:
                z = reset(z)
            v = np.concatenate([np.asarray(scores(ref[i:i+B],tq[i:i+B],z[i:i+B],
                  poses[f][i:i+B],angle[i:i+B],d['tex'][i:i+B],d['noise'][i:i+B]))
                  for i in range(0,len(x),B)])
            values.append(v)
        costs.append(np.stack(values,1))
        print(action,'done',time.time(),flush=True)
    return dict(observed=costs[0][:,:,0],clean=costs[0][:,:,1],transfer=costs[1][:,:,1])


if __name__=='__main__':
    out = Path(sys.argv[1])
    d = dict(np.load(out/'train-features.npz'))
    np.savez(out/'labels.npz',**labels(d))
