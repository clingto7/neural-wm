"""Round E. MJX forward AD of the nine parameters on a fixed convex topology."""

import jax
import jax.numpy as j
import numpy as np
from mujoco import mjx
from mujoco.mjx._src import math

from cone import guarded
from physical import BASE, HI, LO, NAMES, SCALE, World
from world import FPS, HZ, N

names = (*NAMES, "com_z")
base = np.r_[BASE, 0.0]
scale = np.r_[SCALE, 0.008]
lo = np.r_[LO, -0.015]
hi = np.r_[HI, 0.015]


def simulator(b, *, legacy=False, anchor=None):
    jax.config.update("jax_enable_x64", True)
    native, tensor, _ = World(b).model(BASE)
    m = mjx.put_model(native)
    d = mjx.make_data(m)
    mesh = m._impl.mesh_convex[0]
    body = native.geom("body").id
    wall = native.geom("wall").id
    rot = math.quat_to_mat(m.geom_quat[body])
    local = mesh.vert @ rot.T + m.geom_pos[body]

    def rollout(x, control):
        mu, mass, inertia, width, cx, cy, hx, hy, cz = x
        com = j.array([cx, cy, cz])
        vx, vy, impulse, arm, y = control
        v = j.array([vx, vy, 0.0])
        torque = j.array([0.0, 0.0, arm * j.linalg.norm(v)]) - j.cross(com, v)
        if anchor is not None:
            torque += j.cross(j.asarray(anchor) - b["center"], v)
        elif not legacy:
            # d1 reference uses the current COM height and arm * SPEED for yaw.
            # Reproduce that synthetic convention without reading the oracle mass.
            torque = j.array([0.0, 0.0, arm * j.linalg.norm(v) / mass]) - j.cross(
                com.at[2].set(0.0), v
            )
        velocity = j.concatenate(
            [
                j.where(impulse, v / mass, v),
                impulse * j.linalg.solve(tensor * mass * inertia, torque),
            ]
        )
        center = m.geom_pos[body] * j.array([width, width, 1])
        gp = (
            m.geom_pos.at[wall, 1]
            .set(y)
            .at[body]
            .set(center + j.array([hx, hy, 0.0]) - com)
        )
        # MJX plane_convex uses only vert. Scale in object axes before rotating back.
        vert = (local * j.array([width, width, 1]) - center) @ rot
        weights = m.body_invweight0[1] / j.array([mass, mass * inertia])
        model = m.replace(
            geom_pos=gp,
            body_mass=m.body_mass.at[1].set(mass),
            body_inertia=m.body_inertia * mass * inertia,
            body_invweight0=m.body_invweight0.at[1].set(weights),
            dof_invweight0=j.repeat(weights, 3),
            pair_friction=m.pair_friction.at[:, :2].set(mu * j.array([[1.0], [0.2]])),
            _impl=m._impl.replace(mesh_convex=(mesh.replace(vert=vert),)),
        )
        init = d.replace(qpos=d.qpos.at[:3].add(com), qvel=velocity)

        def step(state, _):
            state = mjx.step(model, state)
            return state, state.qpos

        stride = HZ // FPS
        _, poses = jax.lax.scan(step, init, None, length=(N - 1) * stride)
        q = j.vstack([init.qpos, poses[stride - 1 :: stride]])
        return q.at[:, :3].add(-jax.vmap(lambda r: math.rotate(com, r))(q[:, 3:]))

    forward = jax.jit(rollout)

    def both(x, c):
        q = rollout(x, c)
        return q, q

    jac = jax.jit(jax.jacfwd(both, has_aux=True))

    def run(x, a, grad=False):
        c = j.array(
            [*a.xy, float(a.impulse), a.arm, a.wall if a.wall is not None else 5.0]
        )
        if grad:
            g, q = jac(x, c)
            return np.asarray(q), np.asarray(g)
        return np.asarray(forward(x, c))

    return guarded(run)


if __name__ == "__main__":
    import sys
    import time

    from interventions import TRAIN

    sim = simulator(dict(np.load(sys.argv[1] + "/cup.npz")))
    for a in TRAIN:
        t = time.time()
        q, g = sim(base, a, True)
        print(
            time.time() - t, q[-1], np.linalg.norm(g * scale, axis=(0, 1)), flush=True
        )
        print(np.max(abs(q - sim(base, a))))
