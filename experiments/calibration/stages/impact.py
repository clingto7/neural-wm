"""6H. Approximate the time shift at a single transverse flight/contact transition."""
import numpy as np
from dynamics import jax, jnp, mjx, native_model, scaled


def tangent(q, v):
    # MuJoCo free joint angular velocity is local, q is wxyz.
    w, r, omega = q[:,3:4], q[:,4:], v[:,3:]
    return np.column_stack((v[:,:3], -.5*(r*omega).sum(1),
                            .5*(w*omega+np.cross(r,omega))))


def impact_solver(hz=960, *, proxy=None):
    assert hz in (960,1920)
    model = native_model(**(proxy or {}))
    model.opt.timestep = 1/hz
    base = mjx.put_model(model)
    init = mjx.make_data(base)
    stride = hz//30

    def simulate(params, vec, impulse):
        mass, gravity, shift = params
        m = scaled(base, mass, gravity)
        vel = jnp.where(impulse, vec/mass, vec)
        # Auxiliary time tangent along the incoming free flight. Always evaluated at zero.
        start = init.replace(qpos=init.qpos.at[:3].add(shift*vel),
                             qvel=init.qvel.at[:3].set(vel+shift*m.opt.gravity))

        def step(state, _):
            nxt = mjx.step(m, state)
            # This model has exactly one candidate geom pair. Contact is evaluated
            # before integration, so the first active tick indexes the incoming state.
            active = nxt._impl.contact.dist[0] < 0
            return nxt, (nxt.qpos, nxt.qvel, active)

        _, (pos,vel,active) = jax.lax.scan(step, start, None, length=hz)
        track = jnp.vstack((start.qpos,pos))
        q = track[::stride]
        v = jnp.vstack((start.qvel,vel))[::stride]
        hit = jnp.argmax(active)
        # Height is the normal coordinate for this particular horizontal floor.
        return (q,track[hit,2]), (q,v,active,track)

    derivative = jax.jit(jax.jacfwd(simulate,has_aux=True))

    def predict(p, action):
        assert action['kind'] in ('velocity_m_s','impulse_N_s')
        (jac, height), aux = derivative(np.r_[p,0.], np.asarray(action['vector'],float),
                                        action['kind']=='impulse_N_s')
        q,v,active,track = map(np.asarray,aux)
        jac, height = np.asarray(jac), np.asarray(height)
        ticks = np.flatnonzero(active)
        assert np.abs(track[:,:2]).max()<1.88 and track[:,2].max()<2.48
        if not len(ticks) or ticks[-1]-ticks[0]+1!=len(ticks) or height[2]>=-1e-6:
            raise ValueError('Expected one non-grazing contact interval')
        raw = jac[:,:,:2]
        aligned = raw.copy()
        dt = -height[:2]/height[2]
        after = np.arange(len(q))*stride > ticks[0]
        # Shift the incoming state to keep the hit at the same tick, then undo
        # that time shift at observation. Do not modify the forward trajectory.
        aligned[after] += (jac[after,:,2]-tangent(q,v)[after])[:,:,None]*dt
        assert np.isfinite(aligned).all()
        return q, raw, aligned, int(ticks[0])
    return predict
