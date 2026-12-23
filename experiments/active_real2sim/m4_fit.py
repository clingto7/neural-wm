"""Frozen-geometry MJX -> gsplat visual fitting on one public sweep."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from geometry_ab import compact
from m31_world import build, select, file_hash
from m32 import initialize, snapshot, update
from m33 import load_clip
from m4_replay import motion, native, model
from m4_sensitivity import KEYS, Replay
from public_asset import gaussians
from splat_loss import loss


def matrices(q):
    a, b, c, d = torch.nn.functional.normalize(q[:, 3:], dim=-1).unbind(-1)
    rot = torch.stack([1-2*(c*c+d*d), 2*(b*c-a*d), 2*(b*d+a*c),
                       2*(b*c+a*d), 1-2*(b*b+d*d), 2*(c*d-a*b),
                       2*(b*d-a*c), 2*(c*d+a*b), 1-2*(b*b+c*c)], -1)
    return torch.cat((rot.reshape(-1,3,3), q[:,:3,None]), dim=-1)


def visual(world, clip, poses, jac=None):
    idx = clip['indices']
    q = torch.tensor(np.asarray(poses)[idx], dtype=torch.float64, requires_grad=jac is not None)
    value, _, parts = loss(world, clip, matrices(q), (1.,625.))
    if not torch.isfinite(value) or not any(c['foreground'] for c in parts['counts']):
        raise ValueError('invalid visual supervision')
    metrics = {k:float(parts[k].detach()) for k in ('mask','depth_m2','rgb')}
    metrics.update(objective=float(value.detach()))
    if jac is not None:
        grad, = torch.autograd.grad(value, q)
        metrics['gradient'] = np.einsum('ij,ijk->k', grad.numpy(), np.asarray(jac)[idx]).tolist()
    return metrics


def direction_check(world, clip, replay, samples, p, step, gradient):
    # Training data only. Contact switches can reverse the local descent direction.
    rows = []
    for h in (1e-4, .01, .1, 1.):
        sides = [visual(world, clip, replay.predict(p + sign*h*step, samples))
                 for sign in (-1, 1)]
        rows.append(dict(scale=h, negative=sides[0], positive=sides[1],
                         derivative=(sides[1]['objective']-sides[0]['objective'])/(2*h),
                         analytic=float(gradient@step)))
    return rows


def fit(saved, clip, steps, *, diagnostic=False):
    replay = Replay(saved)
    world = saved['world']
    samples = motion(clip['tcp'], replay.dt)
    p = replay.initial
    scales = np.array([.002,.002,.04,.04])
    bounds = np.array([saved['belief']['bounds'][k] for k in KEYS])
    history = []
    rate = 1.
    sign = -1
    for i in range(steps+1):
        jac, poses = replay.jac(p, samples)
        row = visual(world, clip, poses, jac)
        g = scales*np.array(row['gradient'])
        if not np.isfinite(g).all():
            raise ValueError('nonfinite parameter derivative')
        if not i or row['objective'] < history[best]['objective']:
            best = i
            sign = -1
            anchor, direction = p, g / max(np.linalg.norm(g), 1e-14)
        else:
            sign *= -1
            if sign < 0:
                rate *= .5
        if diagnostic and i == 0:
            row['direction_check'] = direction_check(world,clip,replay,samples,p,
                                                    -scales*direction,np.array(row['gradient']))
        row.update(params=p.tolist(), accepted=best==i)
        history.append(row)
        print(i, row, flush=True)
        p = np.clip(anchor + sign*rate*scales*direction, *bounds.T)
    belief = update(saved['belief'], dict(zip(KEYS, map(float, anchor))))
    return snapshot(world, belief), history, replay


def score(saved, replay, clip):
    m = model(saved)
    inputs = motion(clip['tcp'], replay.dt)
    p = np.array([saved['belief']['values'][k] for k in KEYS])
    return dict(mjx=visual(saved['world'],clip,replay.predict(p,inputs)),
                native=visual(saved['world'],clip,native(m,inputs)))


def metadata(path, clip):
    return dict(sha256=file_hash(path), frames=clip['frame_ids'].tolist(),
                times_s=clip['times'].tolist(), indices=clip['indices'].tolist())


def main(train, held, out, steps):
    out.mkdir()
    t = perf_counter()
    world = compact(build(train, out/'geometry', line=1))
    world['splats'] = gaussians(select(train, 1, 0)[1], world)[0]
    belief = initialize(world,mass=.22,opened=KEYS,
                        values=dict(zip(KEYS,[0.,0.,.4,.45])),
                        bounds=dict(zip(KEYS,[[-.045,.045],[-.06,.05],[.12,.8],[.1,.9]])))
    start = snapshot(world,belief)
    clip = load_clip(train)
    frozen, history, replay = fit(start, clip, steps, diagnostic=True)
    artifact = out/'frozen.json'
    artifact.write_text(json.dumps(frozen,allow_nan=False))
    result = dict(training=metadata(train,clip), history=history, keys=KEYS,
                  frozen_sha256=file_hash(artifact), elapsed_fit_s=perf_counter()-t)
    (out/'training.json').write_text(json.dumps(result,allow_nan=False))
    test = load_clip(held)
    result.update(held=metadata(held,test))
    for label, src in [('train',clip),('held',test)]:
        result[label+'_scores'] = [score(s,replay,src) for s in (start, frozen)]
    result['elapsed_total_s'] = perf_counter()-t
    (out/'result.json').write_text(json.dumps(result,allow_nan=False,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('train','held','out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--steps',type=int,choices=range(1,33),default=10)
    main(**vars(parser.parse_args()))
