"""4C-1. CPU state-only identification with MJX forward sensitivities."""
import argparse
import json
from time import perf_counter

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np
from scipy.optimize import least_squares


jax.config.update("jax_enable_x64", True)
HZ = 240


def simulator(scene, baseline, substeps):
    # Translation-only rig. No angular or lateral confounds in the friction test.
    ball = scene == "ball"
    free = scene == "free"
    shape = 'type="sphere" size=".1"' if ball else 'type="box" size=".2 .15 .05"'
    plane = '' if free else '<geom name="floor" type="plane" size="5 5 .1"/>'
    cone = "pyramidal" if ball or baseline else "elliptic"
    contact = 'solref=".01 1" condim="3" friction=".25 .25"'
    if ball:
        contact = f'solref="{-10000*substeps**2} {-20*substeps}" condim="1"'
    elif not baseline:
        contact += ' solreffriction=".5 1"'
    pair = '' if free else f'<contact><pair geom1="floor" geom2="object" {contact}/></contact>'
    xml = f"""<mujoco>
    <option timestep="{1/(HZ*substeps)}" iterations="8" cone="{cone}"/>
    <worldbody>{plane}
    <body>
      <joint type="slide" axis="1 0 0"/>
      <joint type="slide" axis="0 0 1"/>
      <geom name="object" mass="1" {shape}/>
    </body></worldbody>{pair}</mujoco>"""
    base = mjx.put_model(mujoco.MjModel.from_xml_string(xml))
    initial = mjx.make_data(base)
    steps = 720 if ball else 240
    radius = .1 if ball else .05

    def simulate(params, action):
        force, duration, speed, height = action
        if ball:
            model = base.replace(pair_solref=base.pair_solref.at[0, 1].set(-params[0]*substeps))
        else:
            mass = 1.33 if scene == "friction" else params[0]
            # Single moving body of fixed shape, no armature.
            model = base.replace(body_mass=base.body_mass * mass,
                                 body_inertia=base.body_inertia * mass,
                                 body_invweight0=base.body_invweight0 / mass,
                                 dof_invweight0=base.dof_invweight0 / mass)
            if not free:
                model = model.replace(pair_friction=base.pair_friction.at[0, :2].set(params[-1]))
        data = initial.replace(qpos=jnp.array([0., height + radius]),
                               qvel=jnp.array([speed, 0.]))

        def step(d, i):
            f = jnp.where(i < jnp.rint(duration * HZ * substeps), force, 0.)
            d = mjx.step(model, d.replace(qfrc_applied=jnp.array([f, 0.])))
            return d, d.qpos

        _, positions = jax.lax.scan(step, data, jnp.arange(steps*substeps))
        return jnp.vstack((data.qpos, positions)) - jnp.array([0., radius])

    return jax.vmap(simulate, in_axes=(None, 0))


def run(scene, baseline=False, substeps=1):
    ball = scene == "ball"
    free = scene == "free"
    truth = np.array([20.] if ball else [1.33] if free else [1.33, .196])
    starts = [[8.], [35.], [60.]] if ball else [[2., .25], [1.1, .11], [2.8, .39]]
    lower, upper = ([1.], [100.]) if ball else ([1., .05], [3., .45])
    n = len(truth)
    train = [(2.,)] if ball else [(0, 1, 3), (3, 1, 3)]
    tests = [(h,) for h in (.8, 1.5, 3.)] if ball else [(1.75, .65, 2.5), (4.25, 1, 3.5), (0, 1, 2.25)]

    def actions(items):
        return np.array([(0., 0., 0., a[0]) if ball else (*a, 0.) for a in items], float)

    if scene == "friction":
        train = train[:1]
        tests = [(0., 1., v) for v in (1.5, 2.25, 4.)]
        truth = truth[1:]
        starts = [x[1:] for x in starts]
        lower, upper = lower[1:], upper[1:]
        n = 1
    simulate = simulator(scene, baseline, substeps)
    samples = np.arange(156, 217, 6) if ball else np.array([120, 240])

    if ball and baseline:
        samples = np.arange(24, 721, 24)

    def predict(p):
        return simulate(p, actions(train))[:, samples*substeps, int(ball)].reshape(-1)

    derivative = jax.jit(jax.jacfwd(predict))
    forward = jax.jit(predict)
    evaluate = jax.jit(lambda p: simulate(p, actions(tests)))
    observed = np.asarray(forward(truth))
    expected = np.asarray(evaluate(truth))
    t = perf_counter()
    derivative(jnp.asarray(starts[0][:n])).block_until_ready()
    print(json.dumps(dict(scene=scene, baseline=baseline, substeps=substeps,
                          compile_first_s=perf_counter()-t)), flush=True)

    for start in starts:
        x = np.array(start[:n])
        t = perf_counter()
        jac = np.asarray(derivative(x))
        seconds = perf_counter()-t
        errors = []
        for eps in (1e-4, 1e-6):
            fd = np.stack([(forward(x+delta)-forward(x-delta))/(2*eps)
                           for delta in np.eye(n)*eps], axis=1)
            errors.append((np.linalg.norm(fd-jac, axis=0) /
                           np.maximum(np.linalg.norm(fd, axis=0), 1e-12)).tolist())
        print(json.dumps(dict(scene=scene, start=start[:n], ad_s=seconds,
                              jac=jac.tolist() if not ball else np.linalg.norm(jac),
                              fd_relative=errors, rank=int(np.linalg.matrix_rank(jac)))), flush=True)
        if free:
            np.testing.assert_allclose(jac[-1, 0], -3*241/480/x[0]**2, atol=1e-8)
        if np.linalg.matrix_rank(jac) < n:
            continue
        t = perf_counter()
        fit = least_squares(lambda p: np.asarray(forward(p))-observed, x,
                            jac=lambda p: np.asarray(derivative(p)),
                            bounds=(lower[:n], upper[:n]), max_nfev=40, gtol=1e-12)

        fit_s = perf_counter()-t

        def score(p):
            trajectory = np.asarray(evaluate(p))
            error = (trajectory-expected)[:, ::substeps, int(ball)]
            return dict(rmse_cm=(100*np.sqrt(np.mean(error**2, axis=1))).tolist(),
                        penetration_cm=None if free else float(-100*trajectory[:, :, 1].min()))

        print(json.dumps(dict(scene=scene, start=x.tolist(), fit=fit.x.tolist(),
                              fit_s=fit_s, calls=fit.nfev, before=score(x), after=score(fit.x),
                              train_rmse_cm=100*np.sqrt(np.mean(fit.fun**2)))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--scenes", nargs="+", default=["free", "friction", "slide", "ball"],
                        choices=["free", "friction", "slide", "ball"])
    parser.add_argument("--ball-substeps", type=int, default=1, choices=[1, 4, 8])
    args = parser.parse_args()
    for name in args.scenes:
        run(name, args.baseline, args.ball_substeps if name == "ball" else 1)
