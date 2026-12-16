"""Training-only diagnostic. Profile constant horizontal offset before contact."""
from motion import (np, j, train_input, dynamics, SHOTS, W, H, TARGET,
                    camera, fit, features)


def translate(raw,dx):
    return raw[:,:,np.clip(np.arange(W)-dx,0,W-1)]


def estimate(raw,q):
    # Score the predicted moving silhouette using observed temporal contrast.
    # Known 5C initial state and camera. No image labels or oracle positions.
    V,K = camera(SHOTS['train'][2],TARGET,W,H)
    u,v,z = ((q[:,:3] @ V[:3,:3].T+V[:3,3]) @ K.T).T
    y,x = np.mgrid[:H,:W]+.5
    def contrast(a):
        return np.linalg.norm(a-a.mean(0),axis=-1)
    target = contrast(raw[:len(q)])
    def score(dx):
        distance = np.hypot(x-u[:,None,None]/z[:,None,None]-dx,
                            y-v[:,None,None]/z[:,None,None])
        mask = 1/(1+np.exp((distance-.0865*K[0,0]/z[:,None,None])/1.25))
        a = contrast(mask[...,None])
        return (a*target).sum()/np.linalg.norm(a)
    return max(range(-8,9),key=score)


if __name__ == '__main__':
    raw = train_input()
    sim,diff = dynamics()
    q = np.asarray(sim(j.array([110.,.006]),*SHOTS['train'][:2]))[:9]
    for dx in [0,-5,4,7]:
        image = translate(raw,dx)
        offset = estimate(image,q)
        print('injected',dx,'estimated',offset)
        if dx == 4:
            for label,clip in [('uncorrected',image),('corrected',translate(image,-offset))]:
                ref = clip.reshape(31,H//4,4,W//4,4,3).mean((2,4))
                obs = np.median(ref,axis=0),ref,features(j.asarray(ref))
                for mode in ['rgb','split']:
                    print(label,mode,fit(diff,obs,mode,True))
