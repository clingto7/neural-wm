"""6H. Train on all 31 RGB frames using a common forward model."""
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

from routing import Fit, SCALE, gs, inputs, params, setup
from impact import impact_solver

METHODS = ('raw','aligned','blend','replay')


def errors(fit, x, q, frames, backward):
    values = []
    for i in range(frames):
        mse = (gs.render(x,fit.clip,q[i],fit.binding)-fit.clip[0][i]).square().mean()
        if backward:
            (mse/frames).backward()
        values.append(mse.detach())
    return torch.stack(values).cpu().numpy().astype(float)


def train(fit, fine, mode):
    block, method = mode.split('_')
    assert block in ('P','J') and method in METHODS
    joint = block=='J'
    x = fit.state if joint else fit.initial
    history = []
    for i in range(64):
        p = params(fit.delta)
        q,raw,aligned,tick = fit.run(p,fit.action)
        jac = raw if method=='raw' else aligned
        if method=='blend':
            # Transport both cotangents from the same observation frames.
            # Only the backward model uses a finer integration step.
            jac = .5*(raw+fine(p,fit.action)[1])
        pose = x[0].new_tensor(q, requires_grad=True)
        fit.physics.zero_grad(set_to_none=True)
        fit.visual.zero_grad(set_to_none=True)
        err = errors(fit,x,pose,31,True)
        vjp = pose.grad.cpu().numpy()
        def grad(j):
            return np.einsum('ijk,ij->k', j,vjp)
        fit.delta.grad = torch.from_numpy(grad(jac))*SCALE
        if not torch.isfinite(fit.delta.grad).all():
            raise FloatingPointError(i)
        old = fit.delta.detach().clone()
        fit.physics.step()
        with torch.no_grad():
            fit.delta.clamp_(-1.5,1.5)
            proposal = params(fit.delta)
            trial = None
            if method=='replay':
                tq = fit.run(proposal,fit.action)[0]
                trial = errors(fit,x,x[0].new_tensor(tq),31,False).mean()
                if trial >= err.mean():
                    fit.delta.copy_(old)  # Keep Adam moments even on rejection.
        if joint:
            view = fit.static[i%3]
            (gs.render(x,view)-view[0]).square().mean().backward()
            fit.visual.step()
            gs.constrain(x,fit.initial)
        else:
            assert all(t.grad is None for t in fit.state)
        history.append(dict(before=p.tolist(), after=params(fit.delta).tolist(),
                            proposal=proposal.tolist(), mse=err.mean(), trial=trial,
                            prefix=err[:14].mean(), suffix=err[14:].mean(), tick=tick,
                            grad=grad(jac).tolist(), raw=grad(raw).tolist(),
                            aligned=grad(aligned).tolist()))
    with torch.no_grad():
        final = fit.run(params(fit.delta),fit.action)[0]
        mse = errors(fit,x,x[0].new_tensor(final),31,False)
    return dict(history=history, final_mse=mse.mean(), prefix=mse[:14].mean(),
                suffix=mse[14:].mean())


def main(source, out, case, *modes):
    import gsplat
    print(torch.__version__,gsplat.__version__,torch.cuda.get_device_name())
    original,binding,raw,static,action = inputs(source,'cuda')
    initial,clip,_ = setup(case,original,binding[0],raw,static[0][0])
    assert len(clip[0])==31
    run, fine = impact_solver(), impact_solver(1920)
    out.mkdir(exist_ok=True)
    for mode in modes or [b+'_'+m for b in ('P','J') for m in METHODS]:
        start = monotonic()
        path = out/f'{case}_{mode}.json'
        if path.exists():
            raise FileExistsError(path)
        fit = Fit(run,action,binding,clip,static,initial)
        result = train(fit,fine,mode)
        result['seconds'] = monotonic()-start
        path.write_text(json.dumps(result,allow_nan=False))
        print(case, mode,result['history'][-1]['after'],result['final_mse'],
              round(result['seconds'],1),flush=True)
    print('peak MiB',torch.cuda.max_memory_allocated()/2**20)


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
