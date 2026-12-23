"""Forward sensitivities of the free body's pose on the measured TCP path."""
import numpy as np
from m4_replay import jax, jnp, mj, mjx, model, trajectory

KEYS = ('com_x','com_y','table_friction','tool_friction')


class Replay:
    def __init__(self, snapshot):
        m = model(snapshot)
        self.dt = m.opt.timestep
        self.initial = np.array([snapshot['belief']['values'][k] for k in KEYS])
        b = m.body("estimate")
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, b.iquat)
        R = rot.reshape(3,3)
        inv = R @ np.diag(1/b.inertia) @ R.T
        shift = jnp.asarray((np.trace(inv)*np.eye(3)-inv)/3)
        pair = np.stack((m.pair_geom1, m.pair_geom2), axis=-1)
        table = jnp.asarray((pair==m.geom('table').id).any(axis=1))
        template = mjx.put_model(m)
        start = mjx.make_data(template)

        def predict(params, samples):
            mu = jnp.where(table, params[2], params[3])
            friction = template.pair_friction.at[:, :2].set(mu[:,None])
            ipos = template.body_ipos.at[b.id,:2].set(params[:2])
            c = ipos[b.id]
            # As in M0: average inverse effective mass of translation at free joint.
            weight = 1/template.body_mass[b.id] + c @ shift @ c
            world = template.replace(pair_friction=friction, body_ipos=ipos,
                                     dof_invweight0=template.dof_invweight0.at[:3].set(weight))
            return trajectory(world, start, samples)

        def with_aux(params, samples):
            q = predict(params, samples)
            return q, q

        self.predict = jax.jit(predict)
        self.jac = jax.jit(jax.jacfwd(with_aux, has_aux=True))
