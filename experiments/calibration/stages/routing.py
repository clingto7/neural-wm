"""6G. Split RGB gradients at predicted coverage and intervene on physics alone."""
import hashlib
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

from adaptive import Fit, SCALE, START, gs, params, setup, solver
from residuals import render

SHA = '5c7872cbe9107d9755d00c060ae63e5cbbc33667dd8b285210438675f9631f24'
CASES = ('clean', 'tint', 'geometry', 'stripe', 'camera')
MODES = ('P_full', 'P_mask', 'P_fill', 'J_full', 'J_fill')
N = 14


def parts(rgb, alpha, target, backdrop):
    err = rgb-target
    square = err.square()
    low = (alpha.detach() < .5)[..., None]
    filled = err + (1-alpha[..., None])*backdrop
    return dict(full=square.mean()/N, mask=(square*~low).mean()/N,
                low=(square*low).mean()/N, fill=filled.square().mean()/N)


def project(jac, grads):
    return np.einsum('ijk,ij->k', jac[:N], torch.stack(grads).detach().cpu().numpy())*SCALE.numpy()


def update(fit, mode, backdrop, step):
    joint = mode.startswith('J')
    route = mode.split('_')[1]
    audit = route == 'full' and step in (0, 8, 16, 32, 48, 63)
    keys = ('full', 'mask', 'low', 'fill') if audit else (route,)
    q, jac = fit.simulate(fit.delta, True)
    fit.visual.zero_grad(set_to_none=True)
    fit.physics.zero_grad(set_to_none=True)
    state = fit.state if joint else fit.initial
    values, gradients = {k: [] for k in keys}, {k: [] for k in keys}
    for f in range(N):
        pose = q[f]
        rgb, alpha = render(state, fit.binding, fit.clip, pose)
        losses = parts(rgb, alpha, fit.clip[0][f], backdrop)
        for k in keys:
            values[k].append(losses[k].detach())
            if joint and k == 'full':
                continue
            keep = joint or k != keys[-1]
            gradients[k].append(torch.autograd.grad(losses[k], pose, retain_graph=keep)[0])
        if joint:
            # Same raw visual objective even when the physics cotangent is replaced.
            losses['full'].backward()
            if 'full' in keys:
                gradients['full'].append(q.grad[f].clone())
    g = {k: project(jac, gradients[k]) for k in keys}
    if audit:
        np.testing.assert_allclose(g['full'], g['mask']+g['low'], atol=2e-8, rtol=2e-4)
    row = dict(before=params(fit.delta).tolist(),
               mse={k: float(torch.stack(v).sum()) for k,v in values.items()},
               grad={k: v.tolist() for k,v in g.items()})
    fit.delta.grad = torch.from_numpy(g[route])
    if not torch.isfinite(fit.delta.grad).all():
        raise FloatingPointError(step)
    fit.physics.step()
    with torch.no_grad():
        fit.delta.clamp_(-1.5, 1.5)
    if joint:
        view = fit.static[step%3]
        (gs.render(fit.state, view)-view[0]).square().mean().backward()
        fit.visual.step()
        gs.constrain(fit.state, fit.initial)
    else:
        assert all(p.grad is None for p in fit.state)
    row['after'] = params(fit.delta).tolist()
    return row


def inputs(source, device):
    root = source/'room'
    path = source/'cuda/reconstruction.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    state = torch.load(path, map_location=device, weights_only=True)['state']
    with np.load(root/'control/membership.npz') as data:
        ids = torch.as_tensor(data['labels'] > 0, device=device)
    binding = ids, state[0].new_tensor(START)
    raw = gs.camera(root/'control/clip.npz', device)
    static = [gs.camera(root/f'static/{i}.npz', device) for i in range(3)]
    action = json.loads((root/'control/action.json').read_text())
    return state, binding, raw, static, action


def main(source, out, *cases):
    import gsplat
    print(torch.__version__, gsplat.__version__, torch.cuda.get_device_name())
    original, binding, raw, static, action = inputs(source, 'cuda')
    run = solver()
    out.mkdir(exist_ok=True)
    for case in cases or CASES:
        assert case in CASES
        initial, clip, _ = setup(case, original, binding[0], raw, static[0][0])
        backdrop = clip[0][:N].quantile(.5, dim=0).detach()
        for mode in MODES:
            path = out/f'{case}_{mode}.json'
            if path.exists():
                assert len(json.loads(path.read_text())) == 64
                continue
            start = monotonic()
            fit = Fit(run, action, binding, clip, static, initial)
            rows = [update(fit, mode, backdrop, i) for i in range(64)]
            path.write_text(json.dumps(rows, allow_nan=False))
            print(case, mode, rows[-1]['after'], round(monotonic()-start, 2), flush=True)
    print('peak MiB', torch.cuda.max_memory_allocated()/2**20)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
