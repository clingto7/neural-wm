"""Executable numerical acceptance checks for the rigid-state rollout."""
import json
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .physics import Body, State, graph, rollout, table_body
else:
    from physics import Body, State, graph, rollout, table_body


DT = 1 / 240


def cube(half=.10, mass=1., radius=.03):
    vertices = np.asarray(list(product([-half, half], repeat=3)))
    return Body(vertices, radius, mass, np.eye(3) * mass * (2 * half)**2 / 6, .5, 0.)


def initial(positions, velocities):
    n = len(positions)
    return State(np.array(positions, dtype=float), np.tile([0., 0., 0., 1.], (n, 1)),
                 np.array(velocities, dtype=float), np.zeros((n, 3)))


def validate():
    block = cube()
    local = block.local.copy()
    start = initial([[0, 0, 12]], [[.1, -.3, .8]])
    start.omega[0] = [.7, -.5, .4]
    states = rollout([block], start, DT, 1.)
    n = np.arange(len(states))[:, None]
    gravity = np.array([0., 0., -9.81])
    discrete = start.position + n * DT * start.velocity + gravity * DT**2 * n * (n + 1) / 2
    continuous = start.position + n * DT * start.velocity + .5 * gravity * (n * DT)**2
    pos = np.stack([s.position[0] for s in states])
    free_error = np.max(np.abs(pos - discrete))
    velocity_error = np.max(np.abs([s.velocity[0] - start.velocity[0] - k * DT * gravity
                                    for k, s in enumerate(states)]))
    rigid_error = max(np.max(np.abs((graph([block], s).xyz - s.position[0]) @
                                    Rotation.from_quat(s.quaternion[0]).as_matrix() - local))
                      for s in states)
    assert free_error < 1e-10 and velocity_error < 1e-10
    assert rigid_error < 1e-12 and np.array_equal(local, block.local)

    floor = table_body(.8, .08, restitution=0.)
    drop = initial([[.013, -.017, .55], [0, 0, 0]], [[0, 0, 0], [0, 0, 0]])
    landed = rollout([block, floor], drop, DT, 2.)
    bottom = [np.min(Rotation.from_quat(s.quaternion[0]).apply(local)[:, 2] +
                     s.position[0, 2]) for s in landed]
    penetration = max(0., -min(bottom))
    last = landed[-121:]
    drift = max(np.linalg.norm(s.position[0] - last[0].position[0]) for s in last)
    late_speed = max(np.linalg.norm(s.velocity[0]) for s in last)
    assert penetration < .005 and drift < .001 and late_speed < .01
    assert abs(bottom[-1]) < .001

    pair = [cube(radius=.045), cube(radius=.045)]
    collision = initial([[-.35, 0, 0], [.05, .16, 0]], [[1, 0, 0], [0, 0, 0]])
    hit = rollout(pair, collision, DT, .4, gravity=(0., 0., 0.))
    momentum_residual = max(np.linalg.norm(s.velocity.sum(axis=0) - [1, 0, 0]) for s in hit)
    def angular_momentum(s):
        # Both masses 1 kg, and each local inertia is isotropic.
        return np.sum(np.cross(s.position, s.velocity) + s.omega * pair[0].inertia[0, 0], axis=0)
    spin_residual = max(np.linalg.norm(angular_momentum(s) - angular_momentum(collision)) for s in hit)
    impulse_step = next(i for i in range(1, len(hit)) if hit[i].velocity[1, 0] > 1e-5)
    first = hit[impulse_step]
    assert first.velocity[0, 0] < 1 and first.velocity[1, 0] > 0
    assert np.all(first.omega[:, 2] > 0) and momentum_residual < 1e-10 and spin_residual < 1e-10
    return dict(dt_s=DT, freefall_discrete_error_m=free_error, freefall_velocity_error_m_s=velocity_error,
                freefall_continuum_error_at_1s_m=np.linalg.norm(pos[-1] - continuous[-1]),
                max_local_center_error_m=rigid_error, drop_max_penetration_m=penetration,
                drop_final_half_second_drift_m=drift, drop_final_half_second_max_speed_m_s=late_speed,
                eccentric_impulse_step=impulse_step, eccentric_first_vx_m_s=first.velocity[:, 0].tolist(),
                eccentric_first_omega_z_rad_s=first.omega[:, 2].tolist(),
                max_linear_momentum_residual_kg_m_s=momentum_residual,
                max_angular_momentum_residual_kg_m2_s=spin_residual)


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2))
