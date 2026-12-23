"""Measured 100 Hz tool path driving the M32 estimated body in MJX and MuJoCo."""
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jnp
import mujoco as mj
from mujoco import mjx
import numpy as np

from m32 import model_xml

jax.config.update("jax_enable_x64", True)


def model(saved):
    # A teleported mocap geom has zero contact velocity. Prescribe position
    # AND velocity at every substep. Finite proxy mass is part of the estimate.
    root = ET.fromstring(model_xml(saved))
    tool = root.find(".//body[@name='replay_tool']")
    del tool.attrib["mocap"]
    tool.set("pos", "0 0 0")
    tool.find("geom").set("mass", "10")
    for axis in ("1 0 0", "0 1 0", "0 0 1"):
        ET.SubElement(tool, "joint", type="slide", axis=axis)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def motion(tcp, dt):
    path = np.asarray(tcp, dtype=float)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("need finite measured TCP positions, metres")
    n = round(.01 / dt)
    if n < 1 or not np.isclose(n * dt, .01):
        raise ValueError("physics steps must divide the encoder interval")
    delta = np.diff(path, axis=0)
    x = path[:-1, None] + delta[:, None] * (np.arange(n)[:, None] / n)
    v = np.broadcast_to(delta[:, None] / .01, x.shape)
    return np.concatenate([x, v], axis=-1)


def native(m, samples):
    d = mj.MjData(m)
    poses = [d.qpos[:7].copy()]
    for interval in samples:
        for inputs in interval:
            d.qpos[-3:] = inputs[:3]
            d.qvel[-3:] = inputs[3:]
            mj.mj_step(m, d)
        poses.append(d.qpos[:7].copy())
    if any(w.number for w in d.warning):
        raise RuntimeError("MuJoCo reported a dynamics warning")
    return np.stack(poses)


def trajectory(world, start, samples):
    def tick(d, u):
        d = d.replace(qpos=d.qpos.at[-3:].set(u[:3]), qvel=d.qvel.at[-3:].set(u[3:]))
        return mjx.step(world, d), None

    def interval(d, inputs):
        d, _ = jax.lax.scan(tick, d, inputs)
        return d, d.qpos[:7]

    _, q = jax.lax.scan(interval, start, samples)
    return jnp.vstack((start.qpos[:7], q))


run = jax.jit(trajectory)


def simulate(m, samples):
    world = mjx.put_model(m)
    result = np.asarray(run(world, mjx.make_data(world), samples))
    if not np.isfinite(result).all():
        raise ValueError("nonfinite MJX replay")
    return result


def planar(poses):
    w, x, y, z = poses[:, 3:7].T
    return np.column_stack((poses[:, :2], np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))))
