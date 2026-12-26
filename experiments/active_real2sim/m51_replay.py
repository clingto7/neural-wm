"""Post-execution M5.1 encoder replay. No station state or action references."""
from pathlib import Path
from typing import NamedTuple

import mujoco as mj
import numpy as np

from panda import configure


class Motion(NamedTuple):
    pose: np.ndarray       # inclusive world xyz m, wxyz
    velocity: np.ndarray   # outgoing world m/s, local rad/s
    gaps: list             # intervals longer than nominal 10 ms


def motion(rows, panda_path, *, max_gap_ms=200):
    """One reset epoch. Use sample clock, never polling time or camera cadence."""
    xml = '<mujoco><option/><worldbody><body name="tool"/><camera name="top"/></worldbody></mujoco>'
    model = mj.MjModel.from_xml_string(configure(xml, Path(panda_path)))
    d = mj.MjData(model)
    if not rows or rows[0]["frame"] != 0 or "encoder" not in rows[0]:
        raise ValueError("need reset encoder")
    origin = rows[0]["encoder"]["time_s"]
    ticks, samples, gaps = [], [], []
    last = -1
    for row in rows:
        if row["frame"] < last:
            raise ValueError("epoch reset")
        last = row["frame"]
        if "encoder" not in row:
            continue
        enc = row["encoder"]
        ms = (enc["time_s"] - origin)*1000
        t = round(ms)
        if abs(ms-t) > 1e-5 or t > last or (ticks and t < ticks[-1]):
            raise ValueError("invalid sample clock")
        q = np.asarray(enc["joint_rad"], float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError("invalid joints")
        if ticks and t == ticks[-1]:
            if not np.array_equal(q, d.qpos):
                raise ValueError("conflicting sample")
            continue
        if ticks and t-ticks[-1] > max_gap_ms:
            raise ValueError("encoder gap exceeds limit")
        if ticks and t-ticks[-1] > 10:
            gaps.append((ticks[-1], t))
        d.qpos[:] = q
        mj.mj_forward(model, d)
        tcp = d.site("tcp")
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, tcp.xmat)
        if samples and samples[-1][3:] @ quat < 0:
            quat *= -1
        samples.append(np.r_[tcp.xpos, quat])
        ticks.append(t)
    if len(ticks) < 2:
        raise ValueError("need two distinct samples")
    pose = np.empty((ticks[-1]+1, 7))
    velocity = np.empty((ticks[-1], 6))
    pose[ticks] = samples
    for a, b in zip(ticks, ticks[1:]):
        dt = (b-a)*.001
        v = velocity[a]
        v[:3] = (pose[b, :3]-pose[a, :3])/dt
        mj.mju_subQuat(v[3:], pose[b, 3:], pose[a, 3:])
        v[3:] /= dt
        velocity[a:b] = v
        for i in range(a+1, b):
            pose[i] = pose[a]
            pose[i, :3] += v[:3]*((i-a)*.001)
            mj.mju_quatIntegrate(pose[i, 3:], v[3:], (i-a)*.001)
    return Motion(pose, velocity, gaps)


def model(saved, *, full=False):
    return mj.MjModel.from_xml_string(model_source(saved, full=full))


def model_source(saved, *, full=False):
    """Native reference or bounded collision proxy. Keep original estimated inertia."""
    import xml.etree.ElementTree as ET
    import m32

    from m51_table import table_geom
    from m51_attributes import local_overrides, apply_overrides

    overrides = local_overrides(saved)
    if any(overrides) and not full:
        raise ValueError("single box cannot represent local overrides")

    w = saved["world"]
    table = table_geom(w["table"])
    if abs(w["origin_m"][2] - w["table"]["top_m"]) > 1e-10:
        raise ValueError("table height mismatch")
    if not full:
        boxes = np.asarray(w["boxes_m"])
        bounds = np.r_[boxes[:, :3].min(0), boxes[:, 3:].max(0)]
        saved = dict(saved, world=dict(w, boxes_m=[bounds.tolist()]))
    root = ET.fromstring(m32.model_xml(saved))
    root.find("option").set("timestep", ".001")
    if any(overrides):
        apply_overrides(root, *overrides, keep_visual=False)
    surface = root.find(".//geom[@name='table']")
    if full:
        surface.attrib.update(type="box", pos=m32.numbers(table["pos"]),
                              size=m32.numbers(table["size"]))
    else:
        # Bounding sphere encloses the entire local box at every orientation.
        radius = np.linalg.norm(np.maximum(abs(bounds[:3]), abs(bounds[3:])))
        left, right, bottom, top = w["table"]["support_m"]
        limits = [left+radius, bottom+radius, right-radius, top-radius]
        if not _inside(np, np.asarray(w["origin_m"]), np.asarray(limits)):
            raise ValueError("initial proxy outside support")
        surface.set("user", m32.numbers(limits))
    tool = root.find(".//body[@name='replay_tool']")
    del tool.attrib["mocap"]
    ET.SubElement(tool, "freejoint")
    tool.find("geom").set("mass", "10")
    return ET.tostring(root, encoding="unicode")


def _inside(xp, poses, limits):
    xy = poses[..., :2]
    return xp.all((xy >= limits[:2]) & (xy <= limits[2:]))


def native(m, path):
    """Object states 0..N and direct tip contacts on outgoing steps 0..N-1."""
    d = mj.MjData(m)
    tip = m.geom("tool").id
    states = [d.qpos[:7].copy()]
    hits = []
    for pose, vel in zip(path.pose[:-1], path.velocity, strict=True):
        d.qpos[7:] = pose
        d.qvel[6:] = vel
        mj.mj_step(m, d)
        hits.append(any(tip in c.geom and c.dist <= 0 for c in d.contact))
        states.append(d.qpos[:7].copy())
    if any(w.number for w in d.warning) or not np.isfinite(states).all():
        raise RuntimeError("unstable native replay")
    states = np.stack(states)
    if m.nuser_geom and not _inside(np, states, m.geom("table").user):
        raise ValueError("proxy trajectory outside support")
    return states, np.asarray(hits)


def mjx_replay(m, path):
    """Build rollout(table_friction) -> (poses, contacts). Differentiate via jax.jvp."""
    if m.ngeom != 3 or m.npair != 2 or m.nuser_geom != 4:
        raise ValueError("MJX requires the one-box proxy")
    import jax
    import jax.numpy as jnp
    from mujoco import mjx

    world = mjx.put_model(m)
    start = mjx.make_data(world)
    tip = m.geom("tool").id
    table = m.geom("table").id
    pair, = np.flatnonzero((m.pair_geom1 == table) | (m.pair_geom2 == table))
    inputs = np.column_stack((path.pose[:-1], path.velocity))

    @jax.jit
    def rollout(table_friction):
        friction = world.pair_friction.at[pair, :2].set(table_friction)
        sim = world.replace(pair_friction=friction)

        def tick(d, u):
            d = d.replace(qpos=d.qpos.at[7:].set(u[:7]), qvel=d.qvel.at[6:].set(u[7:]))
            d = mjx.step(sim, d)
            c = d._impl.contact
            hit = jnp.any((c.dist <= 0) & jnp.any(c.geom == tip, axis=1))
            return d, (d.qpos[:7], hit)

        _, (poses, hits) = jax.lax.scan(tick, start, jnp.asarray(inputs))
        poses = jnp.vstack((start.qpos[:7], poses))
        valid = _inside(jnp, poses, jnp.asarray(m.geom("table").user))
        # Fail closed under jit/JVP as well as in eager validation.
        return jnp.where(valid, poses, jnp.nan), hits & valid


    def checked(table_friction):
        poses, hits = rollout(table_friction)
        if not isinstance(poses, jax.core.Tracer) and not bool(jnp.isfinite(poses).all()):
            raise ValueError("unstable or outside support")
        return poses, hits

    return checked
