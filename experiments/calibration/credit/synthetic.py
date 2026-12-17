"""6E controlled attribution study. M6 analytic renderer only, never a 3DGS benchmark."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'motion'/'m6'))
from worlds import B, CASES, INPUT, FEEDBACK, HELD, batch, jac, j, jax
from attribution import STEPS, propose, setup, measured, image
from teach import simulate, mix, reset

SEEDS = range(15000,15003)
TAGS = ['keep','physics','visual'] + [f'P{f:g}V{g:g}' for f,g in STEPS]
JOINT = TAGS.index('P1V1')
TRAIN = np.arange(0,19,2)


def fixture(seed):
    p,y,a,noise = batch(seed)
    dq,q = jac(j.asarray(p[:,:5]),j.array(INPUT))
    d = dict(p=p,y=y,angle=a,noise=noise,q=np.asarray(q),dq=np.asarray(dq),
             mass=simulate(np.c_[p[:,:4],y[:,4]],INPUT),physics=simulate(y,INPUT))
    for case in range(len(CASES)):
        truth,target,tex,mask = setup(d,case)
        b = simulate(truth,FEEDBACK)
        # Cross camera angle and nuisance reset independently on the second action.
        obs = measured(truth,target,a,tex,mask)
        repeat = measured(truth,b,a,tex,mask)
        rotated = measured(truth,b,a+.48,tex,mask)
        aligned = measured(reset(truth),b,a,tex,mask)
        other = measured(reset(truth),b,a+.48,tex,mask)
        yield (p,d['q'],d['dq'],a,tex,obs,repeat,rotated,aligned,other),truth


@jax.jit
def error(p,q,a,tex,obs):
    d = image(p,q,a,tex)-obs
    return j.mean(d*d,axis=(2,3,4))


def replay(bank,action):
    return simulate(bank.reshape(-1,12),action).reshape(len(bank),B,31,7)


def choose(p,q,dq,a,tex,obs,repeat,rotated,aligned,other):
    # No truth, case, contact annotation, or test data enter candidate construction.
    c = np.asarray(propose(p,q,dq,a,tex,obs)[0])
    bank = np.stack([p,c[:,0],c[:,3]]+[mix(p,c[:,2],f,g) for f,g in STEPS])
    qa,qb = [replay(bank,act) for act in (INPUT,FEEDBACK)]
    np.testing.assert_allclose(qa[0],q,atol=1.e-8)
    def score(params,poses,angle,video):
        return np.stack([np.asarray(error(v,u,angle,tex,video)) for v,u in zip(params,poses)])
    same = score(bank,qa,a,obs)
    changed = score(bank,qb,a,repeat)
    turned = score(bank,qb,a+.48,rotated)
    fixed = [reset(v) for v in bank]
    corrected = score(fixed,qb,a,aligned)
    calibrated_view = score(fixed,qb,a+.48,other)
    costs = dict(A=same[:,:,TRAIN].mean(2),suffix=same[:,:,19:].mean(2),
                 A_full=same.mean(2),B=changed.mean(2),B_fit=changed[:,:,TRAIN].mean(2),
                 B_suffix=changed[:,:,19:].mean(2),B_turn=turned.mean(2),
                 B_reset=corrected.mean(2),B_view=calibrated_view.mean(2))
    decisions = {k:v.argmin(0) for k,v in costs.items()}
    for key in ('keep','physics','visual','P1V1'):
        decisions[key] = np.full(B,TAGS.index(key))
    return bank,costs,decisions


def evaluate(bank,truth,a,tex):
    poses = []
    for act in HELD:
        pred = replay(bank,act)
        ref = simulate(truth,act)
        cm = 100*np.sqrt(((pred[:,:,:,:3]-ref[None,:,:,:3])**2).sum(-1).mean(2))
        poses.append(cm)
        if act==HELD[0]:
            rgb = image(reset(truth),ref,a-.54,tex)
            mse = np.stack([np.asarray(error(reset(p),q,a-.54,tex,rgb)) for p,q in zip(bank,pred)])
    return dict(cm=np.mean(poses,axis=0),by_action=np.stack(poses,2),
                rgb=255*np.sqrt(mse.mean(2)),grams=1000*abs(bank[:,:,4]-truth[None,:,4]),
                delta=bank[:,:,:5]-bank[0,:,:5])


def run(out):
    assert set(HELD).isdisjoint({INPUT,FEEDBACK}) and INPUT!=FEEDBACK
    rows = []
    for seed in SEEDS:
        for i,(inputs,truth) in enumerate(fixture(seed)):
            bank,costs,decisions = choose(*inputs)
            scores = evaluate(bank,truth,*inputs[3:5])
            rows.append(dict(**scores,**{'cost_'+k:v for k,v in costs.items()},
                             **{'pick_'+k:v[None] for k,v in decisions.items()}))
            print(seed,CASES[i],scores['cm'][JOINT].mean(),flush=True)
    # candidate, seed, perturbation, world, optional coordinate
    np.savez_compressed(out/'synthetic.npz',tags=TAGS,cases=CASES,seeds=list(SEEDS),
                        **{k:np.stack([r[k] for r in rows],1).reshape(
                            v.shape[0],len(SEEDS),len(CASES),*v.shape[1:]) for k,v in rows[0].items()})


if __name__=='__main__':
    run(Path(sys.argv[1]))
