"""One-step A4 attribution at identical native states, no trajectory refitting."""
import json
import sys

import jax
import jax.numpy as jnp
import mujoco as mj
from mujoco import mjx
import numpy as np

from p17_full import checked_model
from p17_window import calibrate
from p17_window_check import load


def summary(geom, dist, pos, frame, tip):
    geom, dist, pos, frame = map(np.asarray, (geom, dist, pos, frame))
    active = dist <= 0
    tools = active & np.any(geom == tip, axis=1)
    return dict(tool=np.column_stack([geom[tools], dist[tools], pos[tools], frame[tools, 0]]).tolist(),
                support=int((active & ~tools).sum()))


def probe(root):
    data, video, path = load(root)
    m = checked_model(data["saved"])
    sim = mjx.put_model(m)
    base = mjx.make_data(sim)
    tip = m.geom("tool").id

    @jax.jit
    def step(q, v, warm):
        result = mjx.step(sim, base.replace(qpos=q, qvel=v, qacc_warmstart=warm))
        c = result._impl.contact
        return result.qacc, c.geom, c.dist, c.pos, c.frame

    for a, times in [(1500, [1500, 1700, 2556, 2557, 2558, 2620]),
                     (2800, [2800, 2801, 2802, 2810, 2900, 3000, 3200])]:
        s = calibrate(data["saved"]["world"], data["rows"]+video, a, received=a)
        d = mj.MjData(m)
        d.qpos[:7], d.qvel[:6] = s.xyz_wxyz, s.twist
        for t in range(a, max(times)+1):
            d.qpos[7:], d.qvel[6:] = path.pose[t], path.velocity[t]
            if t in times:
                args = [jnp.asarray(x.copy()) for x in (d.qpos, d.qvel, d.qacc_warmstart)]
                acc, *contacts = jax.device_get(step(*args))
            mj.mj_step(m, d)
            if t in times:
                c = d.contact
                row = dict(t=t, native=summary(c.geom, c.dist, c.pos, c.frame.reshape(-1,3,3), tip),
                           mjx=summary(*contacts, tip), delta_acc=(acc-d.qacc)[:6].tolist())
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    probe(sys.argv[1])
