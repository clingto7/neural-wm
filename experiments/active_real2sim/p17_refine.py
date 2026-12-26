"""Numerical sensitivity only. Same shapes, full pairs, material and input ticks."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import jax
import mujoco as mj
import numpy as np

from m51_replay import Motion
from p17_full import checked_model, build, inputs
from p17_full_check import metrics
from p17_window import calibrate, replay
from p17_window_check import load


def refine(path, n):
    poses = np.repeat(path.pose[:-1], n, axis=0)
    velocities = np.repeat(path.velocity, n, axis=0)
    for i, (q, v) in enumerate(zip(poses, velocities)):
        dt = (i % n)*.001/n
        q[:3] += dt*v[:3]
        mj.mju_quatIntegrate(q[3:], v[3:], dt)
    return Motion(np.vstack((poses, path.pose[-1])), velocities, path.gaps)


def check(root, out, n):
    data, video, path = load(root)
    saved = data["saved"]
    m = checked_model(saved)
    out = Path(out)
    out.mkdir()
    m.opt.timestep = .001/n
    sub = refine(path, n)
    np.testing.assert_array_equal(sub.pose[::n], path.pose)
    sim, forward = build(m)
    forward = jax.jit(forward)
    for t, end in [(2800, 3800), (1500, 2800), (0, 1500)]:
        frozen = calibrate(saved["world"], data["rows"]+video, t, received=t)
        start = replace(frozen, tick=t*n)
        ref, _, hits = replay(m, sub, start, end*n)
        direct = np.isin(np.arange(t*n, end*n), hits)
        q, contact, times = map(np.asarray, forward(sim, np.asarray(start.xyz_wxyz),
                                                   np.asarray(start.twist), inputs(sub, start, end*n)))
        np.savez(out/f"sub-{t}.npz", ref=ref, direct=direct, pose=q, contact=contact, times=times)
        row = metrics(ref[::n], direct[::n], q[::n], contact[::n], times[n-1::n])
        row["substep_disagreement"] = float(np.mean(direct != contact))
        print(json.dumps(dict(row, n=n, start_ms=t)), flush=True)


if __name__ == "__main__":
    check(*sys.argv[1:3], int(sys.argv[3]))
