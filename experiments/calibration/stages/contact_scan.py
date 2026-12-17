"""Frozen training-action diagnostic. Sweep gravity only, never select an update."""
from pathlib import Path
import sys
import json

import mujoco as mj
import numpy as np
import torch

from routing import gs, inputs, solver
from dynamics import native_model

POST = (14, 18, 22, 26, 30)


def native(model, gravity, action, hz=960):
    assert hz % 30 == 0 and action['kind'] in ('impulse_N_s', 'velocity_m_s')
    model.opt.timestep = 1/hz
    model.opt.gravity[2] = -gravity
    d = mj.MjData(model)
    d.qvel[:3] = action['vector']
    if action['kind'] == 'impulse_N_s':
        d.qvel[:3] /= model.body_mass[1]
    poses, hits = [d.qpos.copy()], []
    for tick in range(hz):
        mj.mj_step(model, d)
        if d.ncon:
            hits.append(tick)
        if (tick+1) % (hz//30) == 0:
            poses.append(d.qpos.copy())
    assert hits and hits[-1]-hits[0]+1 == len(hits)
    return np.stack(poses), hits


def variations(values, ticks, stride):
    changes = np.abs(np.diff(np.asarray(values)[::stride]))
    cross = np.diff(np.asarray(ticks)[::stride]) != 0
    return dict(jumps=int(cross.sum()), total=float(changes.sum()),
                share=float(changes[cross].sum()/changes.sum()),
                cross_mean=float(changes[cross].mean()), within_mean=float(changes[~cross].mean()))


@torch.no_grad()
def scan(source, out):
    state, binding, clip, _, action = inputs(source, 'cuda')
    # Center a local diagnostic around a training-only estimate from 6D.
    mass, center = json.loads((source/'cuda/clean/physics.json').read_text())
    model = native_model(mass)
    run = solver()
    rows = []
    for i,g in enumerate(center + np.arange(-200,201)*.0005):
        q, hits = native(model, g, action)
        if i%100 == 0:
            np.testing.assert_allclose(q, run(np.array([mass,g]), action)[0], atol=1e-7, rtol=0)
        assert hits[0] < 32*min(POST)
        pose = state[0].new_tensor(q)
        err = torch.stack([(gs.render(state, clip, pose[f], binding)-clip[0][f]).square().mean()
                           for f in POST])
        rows.append(dict(g=g, first=hits[0], last=hits[-1], mse=err.tolist()))
    values = [np.mean(row['mse']) for row in rows]
    scores = {k: [variations(values, [row[k] for row in rows], s) for s in (2,1)]
              for k in ('first','last')}
    print(scores)
    (out/'contact.json').write_text(json.dumps(dict(mass=mass, frames=POST, rows=rows,
                                                   scores=scores), allow_nan=False))


if __name__ == '__main__':
    scan(*map(Path, sys.argv[1:]))
