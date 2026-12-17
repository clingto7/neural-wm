"""6F. Select step lengths for three blocks from actual gsplat renders."""
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from scipy.optimize import lsq_linear

import gs
from dynamics import DEFAULT, START, solver

FRAMES = (1, 4, 7, 10, 13, 14, 18, 22, 26, 30)
CASES = ('clean', 'tint', 'geometry', 'stripe', 'camera', 'registered')
SCALE = torch.tensor([.1, 2.], dtype=torch.float64)


def phase_shift(ref, image):
    # Integer translation of the dynamic camera relative to the paired static view.
    f, g = [torch.fft.rfft2(x.mean(-1)) for x in (ref, image)]
    z = f.conj()*g
    peak = torch.fft.irfft2(z/z.abs().clamp_min(1.e-7), s=ref.shape[:2])
    i = int(peak.argmax())
    h, w = peak.shape
    y, x = divmod(i, w)
    return ((x+w//2) % w-w//2, (y+h//2) % h-h//2)


def setup(case, initial, ids, clip, still):
    state = list(initial)
    video, (view, k) = clip
    shift = (0, 0)
    if case == 'tint':
        state = dict(gs.starts(state))['tint']
    elif case == 'geometry':
        # Corrupt visual binding only. Collision shape and simulated pose stay put.
        state[0] = state[0].clone()
        state[0][ids, 0] += .010
    elif case == 'stripe':
        video = video.clone()
        mid = video.shape[2]//2
        video[:, :, mid-12:mid+12] = .4
    elif case in ('camera', 'registered'):
        video = torch.cat([video[:, :, :1].expand(-1, -1, 4, -1), video[:, :, :-4]], dim=2)
        if case == 'registered':
            shift = phase_shift(still, video[0])
            k = k.clone()
            k[0, :2, 2] += k.new_tensor(shift)
    elif case != 'clean':
        raise ValueError(case)
    return state, (video, (view, k)), shift


def weights(residual, effects):
    # Use a small normalized Gram matrix, never form a per-Gaussian Jacobian.
    m = torch.stack([x.flatten() for x in [*effects, residual]])
    gram = (m @ m.T / m.shape[1]).cpu().double().numpy()
    # min ||r + D w||^2 + .01 sum_i ||D_i||^2 w_i^2, 0 <= w_i <= 1
    a = gram[:-1, :-1]
    reg = .01*np.diag(a)+1.e-14
    factor = np.linalg.cholesky(a+np.diag(reg))
    target = np.linalg.solve(factor, -gram[:-1, -1])
    fit = lsq_linear(factor.T, target, bounds=(0., 1.), method='bvls', tol=1.e-14)
    if not fit.success or not np.isfinite(fit.x).all():
        raise FloatingPointError(fit.message)
    return fit.x


def blend(old, new, w):
    x, d = old
    y, e = new
    return ([torch.lerp(a, b, float(w[1 if i<3 else 2]))
             for i, (a,b) in enumerate(zip(x,y))], torch.lerp(d,e,float(w[0])))


def params(delta):
    return DEFAULT+(delta.detach()*SCALE).numpy()


def snapshot(state, delta):
    return [x.detach().clone() for x in state], delta.detach().clone()


class Fit:
    def __init__(self, run, action, binding, clip, static, initial):
        self.run, self.action, self.binding = run, action, binding
        self.clip, self.static, self.initial = clip, static, initial
        self.state, self.visual = gs.learnable(initial, .25)
        self.delta = torch.zeros_like(SCALE, requires_grad=True)
        self.physics = torch.optim.Adam([self.delta], lr=.065)
        self.rolls = 0
        self.renders = 0

    def simulate(self, d, grad=False):
        poses, jac = self.run(params(d), self.action)
        self.rolls += 1
        return self.state[0].new_tensor(poses, requires_grad=grad), jac

    def step(self, idx):
        # Same 6D joint Adam proposal. Moments persist across damped and rejected steps.
        q, jac = self.simulate(self.delta, True)
        self.visual.zero_grad(set_to_none=True)
        self.physics.zero_grad(set_to_none=True)
        for f in range(14):
            pred = gs.render(self.state, self.clip, q[f], self.binding)
            ((pred-self.clip[0][f]).square().mean()/14).backward()
        grad = np.einsum('ijk,ij->k', jac, q.grad.cpu().numpy())
        self.delta.grad = torch.from_numpy(grad)*SCALE
        if not torch.isfinite(self.delta.grad).all():
            raise FloatingPointError(idx)
        self.physics.step()
        with torch.no_grad():
            self.delta.clamp_(-1.5,1.5)
        view = self.static[idx%3]
        (gs.render(self.state,view)-view[0]).square().mean().backward()
        self.visual.step()
        gs.constrain(self.state,self.initial)
        self.renders += 15

    @torch.no_grad()
    def residual(self, state, q):
        r = [gs.render(state,self.clip,q[i],self.binding)-self.clip[0][i] for i in FRAMES]
        # Static views together have the weight of the dynamic frames together.
        r.extend([(gs.render(state,cam)-cam[0])*(len(FRAMES)/3)**.5 for cam in self.static])
        self.renders += len(r)
        return torch.stack(r)

    @torch.no_grad()
    def adjust(self, base, q, residual, proposal, qp):
        x, _ = base
        y, _ = proposal
        columns = [self.residual(x,qp)-residual,
                   self.residual(y[:3]+x[3:],q)-residual,
                   self.residual(x[:3]+y[3:],q)-residual]
        w = weights(residual, columns)
        trial = blend(base,proposal,w)
        gs.constrain(trial[0],self.initial)
        qt,_ = self.simulate(trial[1])
        rt = self.residual(trial[0],qt)
        return trial,qt,rt,w

    def fit(self, adaptive):
        start = monotonic()
        base = snapshot(self.state,self.delta)
        q,_ = self.simulate(base[1])
        residual = self.residual(base[0],q)
        best = float(residual.square().mean())
        stale = best_step = 0
        best_state = base
        picked, log = {}, []
        for step in range(4,65,4):
            for i in range(step-4, step):
                self.step(i)
            proposed = snapshot(self.state,self.delta)
            qp,_ = self.simulate(proposed[1])
            if adaptive:
                trial,qt,rt,w = self.adjust(base,q,residual,proposed,qp)
            else:
                trial,qt,rt,w = proposed,qp,self.residual(proposed[0],qp),np.ones(3)
            score = float(rt.square().mean())
            if not np.isfinite(score):
                raise FloatingPointError(step)
            improved = score < best
            if improved:
                best, best_step, best_state = score,step,trial
                stale = 0
            else:
                stale += 1
            if improved or not adaptive:
                base,q,residual = trial,qt,rt
            if adaptive:
                with torch.no_grad():
                    self.delta.copy_(base[1])
                    for a,b in zip(self.state,base[0]):
                        a.copy_(b)
            log.append(dict(step=step, weights=w.tolist(), improved=improved, score=score,
                            suffix_mse=float(rt[5:10].square().mean()),best_step=best_step,
                            physical=params(base[1]).tolist(),renders=self.renders,rolls=self.rolls))
            if not adaptive and step in (32,64):
                picked[f'joint{step}'] = (step,base)
            if stale >= 3 and 'stop' not in picked:
                picked['stop'] = (best_step,best_state)
                if adaptive:
                    break
        picked.setdefault('stop',(best_step,best_state))
        if adaptive:
            picked = {'adaptive':picked['stop']}
        else:
            picked['best64'] = (best_step,best_state)
        return picked, dict(seconds=monotonic()-start,log=log)


@torch.no_grad()
def evaluate(run,root,binding,states):
    held = gs.camera(root/'test/held.npz','cuda')
    rows = {}
    for name,(step,(x,d)) in states.items():
        row = dict(step=step,parameters=params(d).tolist(),
                   static_mse=float((gs.render(x,held)-held[0]).square().mean()))
        for clip in ('impulse','velocity','reverse'):
            act = json.loads((root/f'test/{clip}.json').read_text())
            poses,_ = run(params(d),act)
            other = gs.camera(root/f'test/{clip}_other.npz','cuda')
            q = x[0].new_tensor(poses)
            mae = torch.stack([(gs.render(x,other,t,binding)-other[0][i]).abs().mean()
                               for i,t in enumerate(q)]).mean()
            with np.load(root/f'test/{clip}.npz') as data:
                ref = data['poses'][0]
            row[clip] = dict(cm=float(100*np.linalg.norm(poses[:,:3]-ref[:,:3])/np.sqrt(len(ref))),
                             other_mae=float(255*mae))
        row['new_cm'] = (row['velocity']['cm']+row['reverse']['cm'])/2
        rows[name] = row
    return rows


def main(source,out):
    if not torch.cuda.is_available():
        raise SystemExit('Requires CUDA gsplat.')
    import gsplat
    print(torch.__version__,gsplat.__version__,torch.cuda.get_device_name(),flush=True)
    out.mkdir()
    root = source/'room'
    run = solver()
    ckpt = torch.load(source/'cuda/reconstruction.pt',map_location='cuda',weights_only=True)
    assert len(ckpt['log'])==600
    original = ckpt['state']
    with np.load(root/'control/membership.npz') as data:
        ids = torch.as_tensor(data['labels']>0,device='cuda')
    binding = ids,original[0].new_tensor(START)
    raw = gs.camera(root/'control/clip.npz','cuda')
    static = [gs.camera(root/f'static/{i}.npz','cuda') for i in range(3)]
    action = json.loads((root/'control/action.json').read_text())
    frozen = {}
    for case in CASES:
        initial,clip,shift = setup(case,original,ids,raw,static[0][0])
        states = frozen[case] = {}
        history = dict(shift=shift)
        for adaptive in (False,True):
            fit = Fit(run,action,binding,clip,static,initial)
            picked,trace = fit.fit(adaptive)
            states.update(picked)
            history['adaptive' if adaptive else 'joint'] = trace
            print(case,adaptive,len(trace['log'])*4,trace['log'][-1]['best_step'],
                  round(trace['seconds'],1),flush=True)
        (out/f'{case}.json').write_text(json.dumps(history,allow_nan=False,indent=2))
        step,(state,d) = states['adaptive']
        torch.save(dict(step=step,parameters=params(d).tolist(),
                        state=[p.cpu() for p in state]),out/f'{case}.pt')
    # Every parameter choice is frozen before the first test observation is loaded.
    scores = {key:evaluate(run,root,binding,value) for key,value in frozen.items()}
    (out/'evaluation.json').write_text(json.dumps(scores,allow_nan=False,indent=2))
    print('Peak MiB',torch.cuda.max_memory_allocated()/2**20,flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
