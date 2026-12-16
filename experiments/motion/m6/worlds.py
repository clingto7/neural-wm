"""M6 v1: MJX ID 3 at 960 Hz, 0..30 @30 Hz. World axes in meters.
Input: 0.075 N s impulse at COM. Training feedback uses a distinct impulse.
Held-out actions never used to fit or choose policies. Frozen camera roll and yaw.
"""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'m5'))
from experiment import jax,j,roll,jac,scale,lo,hi,anchors

INPUT = (.34,0.,.075)
FEEDBACK = (.28,0.,.052)
HELD = [(.22,0.,.061),(.18,.70,0.),(0.,.48,0.)]
B = 32
CASES = ['camera','appearance','center','mass','physics','mixed','occluded','blank']
# One isotropic spherical Gaussian: local x, std (m), RGB. dx (pixels), gain.
UNIT = np.r_[np.array(scale),.032,.009,.16,.16,.16,1.3,.24]
LOW = np.r_[np.array(lo),-.06,.019,.02,.02,.02,-2.,.5]
HIGH = np.r_[np.array(hi),.06,.07,.95,.95,.95,2.,1.4]


def batch(seed,n=B):
    rng = np.random.default_rng(seed+100000)
    def u(*shape):
        return rng.random((n,*shape))
    p,angle,c = map(np.asarray,anchors(seed,n))
    start = np.c_[p,np.zeros(n),.044*np.ones(n),c,np.zeros(n),np.ones(n)]
    delta = UNIT*(.24+.7*u(12))*np.sign(u(12)-.5)
    delta[:,11] = -abs(delta[:,11])
    # Deliberately put an error in each physical coefficient in physics/mixed.
    truth = np.clip(start+delta,LOW,HIGH)
    noise = np.c_[36+14*u(),(u()-.5)*36,2+3*u(),.1+.6*u()]
    return start,truth,angle,noise


def make(out,split,seeds):
    rows = []
    for seed in seeds:
        p,y,angle,noise = batch(seed)
        dq,q = jac(j.asarray(p[:,:5]),j.array(INPUT))
        d = dict(p=p,y=y,angle=angle,noise=noise,q=np.asarray(q),dq=np.asarray(dq))
        for name,target in [('mass',np.c_[p[:,:4],y[:,4]]),('physics',y[:,:5])]:
            d[name] = np.asarray(roll(j.asarray(target),j.array(INPUT)))
        rows.append(d)
        print(split,seed,flush=True)
    data = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez(out/(split+'.npz'),**data)


if __name__=='__main__':
    out = Path(sys.argv[1])
    make(out,'train',range(12000,12008))
    make(out,'test',range(13000,13003))
