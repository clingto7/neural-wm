"""6A only. Known one-ball-v1 geometry, contact law, release and actions."""
import numpy as np
import mujoco as mj
from mujoco import mjx
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)
START = np.array([-.35, 0., 1.05])
DEFAULT = np.array([.30, 8.7])


def native_model(mass=DEFAULT[0], center=START, radius=.12):
    pos = ' '.join(map(str,map(float,center)))
    return mj.MjModel.from_xml_string(f"""
    <mujoco>
    <option timestep="0.0010416666666666667" cone="elliptic"/>
    <default><geom friction=".15 .001 .001" solref="-50000 -38"/></default>
    <worldbody>
      <geom type="plane" size="0 0 .01"/>
      <body pos="{pos}"><freejoint/><geom type="sphere" size="{float(radius)}" mass="{float(mass)}"/></body>
    </worldbody></mujoco>""")


def scaled(base, mass, gravity):
    scale = mass/DEFAULT[0]
    return base.replace(opt=base.opt.replace(gravity=base.opt.gravity.at[2].set(-gravity)),
                     body_mass=base.body_mass*scale, body_inertia=base.body_inertia*scale,
                     body_subtreemass=base.body_subtreemass*scale,
                     body_invweight0=base.body_invweight0/scale,
                     dof_invweight0=base.dof_invweight0/scale, dof_M0=base.dof_M0*scale)


def solver():
    base = mjx.put_model(native_model())
    init = mjx.make_data(base)

    def simulate(params, vec, impulse):
        mass, gravity = params
        m = scaled(base, mass, gravity)
        vel = jnp.where(impulse, vec/mass, vec)
        start = init.replace(qvel=init.qvel.at[:3].set(vel))

        def step(state, _):
            nxt = mjx.step(m, state)
            return nxt, nxt.qpos

        _, track = jax.lax.scan(step, start, None, length=960)
        q = jnp.vstack((start.qpos, track))[::32]
        return q, (q, track)

    deriv = jax.jit(jax.jacfwd(simulate, has_aux=True))

    def predict(params, action):
        assert action['kind'] in ('impulse_N_s','velocity_m_s')
        jac, (q, track) = deriv(params, np.array(action['vector'],float),
                                      action['kind']=='impulse_N_s')
        # Omitted walls/ceiling must remain clear at every integration tick.
        xyz = np.asarray(track)[:,:3]
        assert np.abs(xyz[:,:2]).max() < 1.88 and xyz[:,2].max() < 2.48
        q, jac = np.asarray(q), np.asarray(jac)
        assert np.isfinite(jac).all() and np.isfinite(q).all()
        return q, jac
    return predict
