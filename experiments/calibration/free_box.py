"""6-DoF MJX box. Outputs are xyz (m) and wxyz, with frame 0 included."""
import json

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

jax.config.update("jax_enable_x64", True)
HZ = 240
FRAMES = np.arange(30, 121, 30)
# World +x force N, duration in steps, initial vx m/s, local y lever m.
TRAIN = np.array([[0, 0, 3, 0], [3, 120, 3, .09]])
TEST = np.array([[1.75, 78, 2.5, -.11], [4.25, 96, 3.5, .06], [0, 0, 2.25, 0]])
TARGET = np.array([1.33, .196])
STARTS = np.array([[2, .25], [1.1, .11], [2.8, .39]])
BOUNDS = ([1., .05], [3., .45])
HALF = np.array([.2, .15, .05])


def simulator(*, variable_gravity=False):
    xml = f"""<mujoco>
    <option timestep="{1/HZ}" iterations="8" cone="pyramidal"/>
    <worldbody>
      <geom name="floor" type="plane" size="5 5 .1"/>
      <body pos="0 0 .05"><freejoint/>
        <geom name="box" type="box" size=".2 .15 .05" mass="1"/>
      </body>
    </worldbody>
    <contact><pair geom1="floor" geom2="box" friction=".25 .25"
        solref="-5000 -6" condim="3"/></contact>
    </mujoco>"""
    base = mjx.put_model(mujoco.MjModel.from_xml_string(xml))
    initial = mjx.make_data(base)

    def simulate(params, action):
        m, mu = params[:2]
        model = base.replace(body_mass=base.body_mass*m, body_inertia=base.body_inertia*m,
                             body_invweight0=base.body_invweight0/m,
                             dof_invweight0=base.dof_invweight0/m,
                             pair_friction=base.pair_friction.at[0, :2].set(mu))
        if variable_gravity:
            model = model.replace(opt=base.opt.replace(gravity=base.opt.gravity.at[2].set(-params[2])))
        force, duration, speed, offset = action
        data = initial.replace(qvel=initial.qvel.at[0].set(speed))

        def step(d, i):
            w, x, y, z = d.qpos[3:]
            # Rotate local +y into world coordinates, then r cross F about COM.
            arm = offset*jnp.array([2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)])
            f = jnp.array([jnp.where(i < duration, force, 0.), 0., 0.])
            wrench = jnp.concatenate((f, jnp.cross(arm, f)))
            d = mjx.step(model, d.replace(xfrc_applied=d.xfrc_applied.at[1].set(wrench)))
            return d, d.qpos

        _, q = jax.lax.scan(step, data, jnp.arange(120))
        return jnp.vstack((data.qpos, q))

    return jax.vmap(simulate, in_axes=(None, 0))


def score(q, ref):
    q, ref = np.asarray(q), np.asarray(ref)
    xyz = np.linalg.norm(q[..., :3]-ref[..., :3], axis=-1)
    angle = 2*np.arccos(np.clip(abs((q[..., 3:]*ref[..., 3:]).sum(-1)), 0, 1))
    rot = Rotation.from_quat(q[..., [4, 5, 6, 3]].reshape(-1, 4)).as_matrix()
    bottom = q[..., 2].ravel()-abs(rot[:, 2])@HALF
    return dict(cm=100*np.sqrt(np.mean(xyz**2, axis=1)).mean(),
                deg=np.rad2deg(np.sqrt(np.mean(angle**2, axis=1))).mean(),
                penetration_mm=max(0., -1000*bottom.min()))


def check(fun, p, jac):
    errors = {}
    for h in (1e-4, 1e-6):
        fd = np.stack([(fun(p+d)-fun(p-d))/(2*h) for d in np.eye(2)*h], axis=-1)
        errors[h] = (np.linalg.norm((fd-jac).reshape(-1, 2), axis=0) /
                     np.maximum(np.linalg.norm(fd.reshape(-1, 2), axis=0), 1e-12)).tolist()
    return errors


def main():
    sim = simulator()
    sample = jax.jit(lambda p: (sim(p, TRAIN)[:, FRAMES]*jnp.array([1.]*3+[.4]*4)).ravel())
    jac = jax.jit(jax.jacfwd(sample))
    test = jax.jit(lambda p: sim(p, TEST))
    obs, ref = sample(TARGET), test(TARGET)
    print("final yaw deg", np.rad2deg(2*np.arctan2(ref[:, -1, 6], ref[:, -1, 3])))
    for p in STARTS:
        errors = check(sample, p, jac(p))
        print("diagnostic", p, errors)
        fit = least_squares(lambda x: np.asarray(sample(x)-obs), p,
                            jac=lambda x: np.asarray(jac(x)), bounds=BOUNDS, max_nfev=35)
        print(json.dumps(dict(start=p.tolist(), fd=errors, fit=fit.x.tolist(), calls=fit.nfev,
                              before=score(test(p), ref), after=score(test(fit.x), ref))))


if __name__ == "__main__":
    main()
