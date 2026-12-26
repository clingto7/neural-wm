"""Full-scene MJX conditional rollout. No one-box replacement or contact cap."""
import math
import mujoco as mj
import numpy as np

import m32
from m51_replay import model


def checked_model(saved):
    m = model(saved, full=True)
    boxes = np.asarray(saved["world"]["boxes_m"])
    body = m.body("estimate")
    if body.id != 1 or m.ngeom != len(boxes)+2 or m.npair != 2*len(boxes) or m.opt.timestep != .001:
        raise ValueError("unexpected full model layout")
    v = saved["belief"]["values"]
    np.testing.assert_allclose(body.mass, v["mass"])
    np.testing.assert_allclose(body.ipos, [v[n] for n in m32.COM])
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, body.iquat)
    rot = mat.reshape(3, 3)
    inertia = rot @ np.diag(body.inertia) @ rot.T
    np.testing.assert_allclose(inertia[[0,1,2,0,0,1],[0,1,2,1,2,2]],
                               [v[n] for n in m32.INERTIA], atol=1e-10)
    pairs = {frozenset((a,b)): i for i,(a,b) in enumerate(zip(m.pair_geom1, m.pair_geom2))}
    for i, box in enumerate(boxes):
        geom = m.geom(f"solid_{i}")
        np.testing.assert_allclose(np.r_[geom.pos-geom.size, geom.pos+geom.size], box, atol=1e-10)
        for partner in ("table", "tool"):
            pair = pairs[frozenset((geom.id, m.geom(partner).id))]
            np.testing.assert_allclose(m.pair_friction[pair, :2], v[partner+"_friction"])
            e = v[partner+"_restitution"]
            damping = 1 if not e else -math.log(e)/math.hypot(math.pi, math.log(e))
            np.testing.assert_allclose(m.pair_solref[pair], [-2500, -100*damping])
    return m


def inputs(path, start, end):
    return np.column_stack((path.pose[start.tick:end], path.velocity[start.tick:end]))


def build(m):
    import jax
    import jax.numpy as jnp
    from mujoco import mjx

    if m.nuser_geom or m.npair != 2*(m.ngeom-2):
        raise ValueError("full asset required")
    sim = mjx.put_model(m)
    base = mjx.make_data(sim)
    for field in ("geom_size", "geom_pos", "body_mass", "body_ipos", "body_inertia",
                  "body_iquat", "pair_geom1", "pair_geom2", "pair_friction", "pair_solref"):
        np.testing.assert_allclose(getattr(sim, field), getattr(m, field), atol=1e-10)
    tip = m.geom("tool").id

    def rollout(world, pose, velocity, commands):
        d = base.replace(qpos=base.qpos.at[:7].set(pose), qvel=base.qvel.at[:6].set(velocity))

        def step(state, command):
            state = state.replace(qpos=state.qpos.at[7:].set(command[:7]),
                                  qvel=state.qvel.at[6:].set(command[7:]))
            nxt = mjx.step(world, state)
            c = nxt._impl.contact
            hit = jnp.any((c.dist <= 0) & jnp.any(c.geom == tip, axis=1))
            return nxt, (nxt.qpos[:7], hit, nxt.time)

        _, (q, hits, times) = jax.lax.scan(step, d, commands)
        return jnp.vstack((d.qpos[:7], q)), hits, times
    return sim, rollout
