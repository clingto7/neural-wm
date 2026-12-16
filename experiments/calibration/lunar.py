"""Lunar identification with a two-free-joint MJX rollout."""
import numpy as np
import jax
import jax.numpy as jnp
from mujoco import mjx
from gravity import world, HZ, STEPS, MOON, INITIAL

TRUTH = np.r_[MOON, 65.]
START = np.r_[INITIAL, 110.]
# ball vx, height, y, box push step, force, box initial vx, push duration
DROP = (0., 1.5, 0., -1, 0., 0., 0)
SLIDE = (0., 0., 0., -1, 0., 3., 0)
PUSH = (0., 0., 0., 0, 3., 3., 120)
IMPACT = (2.5, 0., 0., -1, 0., 0., 0)
TESTS = [(2.6, 0., .1, -1, 0.), (2., .15, 0., -1, 0.), (2., .22, 0., -1, 0.)]
FRAMES = np.arange(0, STEPS+1, 8)


def dynamics():
    model = world([1., .25, 9.81])
    box = np.where(np.all(np.sort(np.stack([model.pair_geom1, model.pair_geom2], axis=1)) == [0,1], axis=1))[0].item()
    hit = np.where(np.all(np.sort(np.stack([model.pair_geom1, model.pair_geom2], axis=1)) == [1,2], axis=1))[0].item()
    base = mjx.put_model(model)
    initial = mjx.make_data(base)

    def simulate(params, action):
        m, mu, g, b = params
        model = base.replace(
            opt=base.opt.replace(gravity=base.opt.gravity.at[2].set(-g)),
            body_mass=base.body_mass.at[1].set(m),
            body_inertia=base.body_inertia.at[1].multiply(m),
            body_invweight0=base.body_invweight0.at[1].divide(m),
            dof_invweight0=base.dof_invweight0.at[:6].divide(m),
            pair_friction=base.pair_friction.at[box,:2].set(mu),
            pair_solref=base.pair_solref.at[hit,1].set(-b))
        vx, h, y, start, force, speed, duration = action
        data = initial.replace(qpos=initial.qpos.at[8].set(y).at[9].set(.08+h),
                               qvel=initial.qvel.at[0].set(speed).at[6].set(vx))

        def step(d, i):
            f = jnp.where((start >= 0) & (start <= i) & (i < start+duration), force, 0.)
            d = mjx.step(model, d.replace(xfrc_applied=d.xfrc_applied.at[1,0].set(f)))
            return d, d.qpos

        _, q = jax.lax.scan(step, data, jnp.arange(STEPS))
        return jnp.vstack((data.qpos, q))[FRAMES]

    def aux(p, a):
        q = simulate(p, a)
        return q, q
    return jax.jit(simulate), jax.jit(jax.jacfwd(aux, has_aux=True))


if __name__ == "__main__":
    sim, diff = dynamics()
    for a in (IMPACT, DROP, SLIDE, PUSH):
        for p in (START, TRUTH):
            jac, q = map(np.asarray, diff(p,np.array(a)))
            print(a, p, q[15,:3], q[15,7:10], np.where(~np.isfinite(jac).all((1,2)))[0][:4],
                  np.linalg.norm(jac[:16].reshape(-1,4),axis=0),flush=True)
