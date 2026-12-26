"""Full MJX forward sensitivities. No finite differences in the update path."""
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as j
import mujoco as mj
import numpy as np
from mujoco.mjx._src.math import quat_mul, quat_to_mat

import m32
from p17_full import checked_model, build, inputs
from p17_window import calibrate
from p17_window_check import load

SCALE = np.array([.025, .002, .002, .002, *([1e-5]*6), .05, .02, .05, .02])
STEPS = (1e-5, .001, .1)
DIRECTIONS = dict(zip(m32.NAMES, np.eye(14)))
DIRECTIONS.update(all=np.ones(14)/np.sqrt(14), coupled=np.array([1,-1]*7)/np.sqrt(14))


def parameters(saved):
    # Restitution at exactly zero is a boundary, so probe the interior.
    return np.array([.1 if n.endswith("restitution") else saved["belief"]["values"][n]
                     for n in m32.NAMES])


def material(sim, theta):
    mass = theta[0]
    xx, yy, zz, xy, xz, yz = theta[4:10]
    inertia = j.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    eig, axes = j.linalg.eigh(inertia)
    eig, axes = eig[::-1], axes[:, ::-1]
    # Choose the local principal-axis chart nearest to the initial compiler frame.
    q = sim.body_iquat[1]
    delta = quat_to_mat(q).T @ axes
    delta = delta * j.where(j.diag(delta) < 0, -1., 1.)
    skew = delta - delta.T
    dq = j.array([1+j.trace(delta), skew[2,1], skew[0,2], skew[1,0]])
    quat = quat_mul(q, dq/j.linalg.norm(dq))
    table = (sim.pair_geom1 == 0) | (sim.pair_geom2 == 0)
    mu = j.where(table, theta[10], theta[12])
    e = j.where(table, theta[11], theta[13])
    log_e = j.log(j.maximum(e, 1e-30))
    return sim.replace(
        body_mass=sim.body_mass.at[1].set(mass),
        body_subtreemass=sim.body_subtreemass.at[:2].add(mass-sim.body_mass[1]),
        body_invweight0=sim.body_invweight0.at[1].set(j.array([1/mass, j.mean(1/eig)])),
        body_ipos=sim.body_ipos.at[1].set(theta[1:4]),
        body_inertia=sim.body_inertia.at[1].set(eig),
        body_iquat=sim.body_iquat.at[1].set(quat),
        pair_friction=sim.pair_friction.at[:, :2].set(mu[:, None]),
        pair_solref=sim.pair_solref.at[:, 1].set(j.where(e == 0, -100., 100*log_e/j.hypot(j.pi, log_e))))


def validate(saved, sim, theta):
    changed = dict(saved, belief=m32.update(saved["belief"], dict(zip(m32.NAMES, theta))))
    m = checked_model(changed)
    updated = material(sim, j.asarray(theta))
    for k in ("body_mass", "body_subtreemass", "body_invweight0", "body_ipos",
              "body_inertia", "pair_friction", "pair_solref"):
        np.testing.assert_allclose(getattr(updated, k), getattr(m, k), atol=1e-9, rtol=1e-6)
    mat = np.array(quat_to_mat(updated.body_iquat[1]))
    np.testing.assert_allclose(mat @ np.diag(updated.body_inertia[1]) @ mat.T,
                               np.array(theta[4:10])[[[0,3,4],[3,1,5],[4,5,2]]], atol=1e-10)


def prepare(root, t=2800, length=300):
    data, video, path = load(root)
    saved = data["saved"]
    m = checked_model(saved)
    if m.geom("table").id != 0:
        raise ValueError("unexpected table id")
    start = calibrate(saved["world"], data["rows"]+video, t, received=t)
    sim, forward = build(m)
    u = inputs(path, start, t+length)
    if len(u) != length or not jax.config.x64_enabled:
        raise ValueError("incomplete inputs or x64 disabled")
    pose, speed = j.asarray(start.xyz_wxyz), j.asarray(start.twist)

    def simulate(world, theta, controls):
        q, hits, _ = forward(material(world, theta), pose, speed, controls)
        return q, hits

    def sensitivity(world, theta, controls, direction):
        def positions(x):
            return simulate(world, x, controls)[0]
        return jax.jvp(positions, (theta,), (direction,))
    return saved, video, start, sim, u, jax.jit(simulate), jax.jit(sensitivity)


def run(root, out):
    saved, video, start, sim, u, forward, sensitivity = prepare(root)
    out = Path(out)
    out.mkdir()
    x = parameters(saved)
    print(jax.devices(), start.pin, flush=True)
    for check in (x, x+.1*SCALE, x-.1*SCALE):
        validate(saved, sim, check)
    q, hits = map(np.asarray, forward(sim, x, u))
    np.testing.assert_array_equal(q[0], start.xyz_wxyz)
    np.savez(out/"base.npz", theta=x, scale=SCALE, pose=q, hits=hits, pin=start.pin)
    for name, vec in DIRECTIONS.items():
        begin = time.monotonic()
        direction = SCALE*vec
        qp, tangent = map(np.asarray, sensitivity(sim, x, u, direction))
        row = dict(direction=direction, tangent=tangent, primal=qp)
        for i, step in enumerate(STEPS):
            for sign, label in ((1, "plus"), (-1, "minus")):
                p, h = map(np.asarray, forward(sim, x+sign*step*direction, u))
                row[label+str(i)] = p
                row[label+str(i)+"_hits"] = h
        np.savez(out/(name+".npz"), **row)
        print(name, "max primal delta", np.max(abs(q-qp)), "first nonfinite",
              np.flatnonzero(~np.isfinite(tangent).all(axis=1))[:1],
              "cost_s", time.monotonic()-begin, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
