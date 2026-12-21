"""Estimated world. Reset from its own scene or carry its own predicted state."""
import jax
import jax.numpy as jnp
from mujoco import mjx
import numpy as np
from scene import drive, model, initial, floor_pairs

jax.config.update("jax_enable_x64", True)


def parameters(value):
    a = np.asarray(value, dtype=float)
    if a.shape not in ((), (3,)) or not np.isfinite(a).all() or a.flat[0] <= 0:
        raise ValueError("expected friction or (friction, dx, dy) in SI")
    return a


class Estimate:
    def __init__(self, pose=None):
        m = model(.25)
        template = mjx.put_model(m)
        self.start = mjx.make_data(template).replace(qpos=jnp.asarray(initial(m).qpos))
        if pose is not None:
            self.start = self.start.replace(qpos=self.start.qpos.at[2:].set(pose))
        pair_ids = jnp.asarray(floor_pairs(m))

        object_id = m.body("object").id

        def run(params, data, command, xy, velocity, measured):
            mu = params if params.ndim == 0 else params[0]
            coeff = template.pair_friction.at[pair_ids, :2].set(mu)
            world = template.replace(pair_friction=coeff)
            if params.ndim:
                ipos = template.body_ipos.at[object_id, :2].add(params[1:])
                world = world.replace(body_ipos=ipos)

            def step(d, inputs):
                u, x, v = inputs
                # Synchronize only the robot, never the object's pose or velocity.
                x = jnp.where(measured, x, d.qpos[:2])
                v = jnp.where(measured, v, d.qvel[:2])
                d = d.replace(qpos=d.qpos.at[:2].set(x), qvel=d.qvel.at[:2].set(v),
                              qfrc_applied=d.qfrc_applied.at[:2].set(drive(u, x, v)))
                d = mjx.step(world, d)
                return d, d.qpos[2:]

            last, poses = jax.lax.scan(step, data, (command, xy[:-1], velocity[:-1]))
            return last, jnp.vstack((data.qpos[2:], poses))

        self._run = jax.jit(run)

        def trajectory(mu, data, command, xy, velocity):
            _, poses = run(mu, data, command, xy, velocity, True)
            return poses, poses

        self._jac = jax.jit(jax.jacfwd(trajectory, has_aux=True))

    def at_pose(self, pose):
        """Share compiled functions; only change the visual initial condition."""
        from copy import copy
        other = copy(self)
        other.start = self.start.replace(qpos=self.start.qpos.at[2:].set(pose))
        return other

    def sensitivity(self, motion, mu):
        """Return full poses and their derivatives w.r.t. friction or the three inputs."""
        if motion.tick[0] != 0:
            raise ValueError("expected reset motion and positive table friction")
        jac, poses = self._jac(parameters(mu), self.start, motion.command, motion.xy, motion.velocity)
        return np.asarray(poses), np.asarray(jac)

    def replay(self, motion, mu, *, state=None, measured=True):
        data = self.start if state is None else state
        if state is None and motion.tick[0] != 0:
            raise ValueError("continuation requires the previous estimated state")
        last, poses = self._run(parameters(mu), data, motion.command, motion.xy,
                                motion.velocity, measured)
        return last, np.asarray(poses)
