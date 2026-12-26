"""Frozen starts for public, upright M5.1 B windows. SI units."""
from dataclasses import dataclass, asdict
import hashlib
import json

import numpy as np
from scipy.ndimage import rotate
from scipy.signal import fftconvolve

from p17_clock import visible, world_points
from target_client import decode_camera


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def surface(world, top):
    rgb, depth = decode_camera(top)
    height = max(b[5] for b in world["boxes_m"])
    distance = top["world_T_camera"][2][3] - world["origin_m"][2] - height
    valid = np.isfinite(depth) & (depth > 0)
    front = valid & (depth >= distance - .012)
    mask = front & (depth <= distance + .012) & (np.linalg.norm(rgb-world["rgb"], axis=2) < 65)
    return mask, front, distance


def register(world, reference, top):
    """Match the visible top at one exposure, ignoring nearer occluders."""
    for key in ("K", "world_T_camera"):
        if top[key] != reference[key]:
            raise ValueError("changed top calibration")
    ref = surface(world, reference)[0]
    target, front, distance = surface(world, top)
    count = int(target.sum())
    if count < max(12, .25*ref.sum()):
        raise ValueError("insufficient visible surface")
    y, x = np.where(ref)
    cy, cx = round(y.mean()), round(x.mean())
    radius = int(np.ceil(np.hypot(y-cy, x-cx).max())) + 1
    patch = np.zeros((2*radius+1, 2*radius+1))
    patch[y-cy+radius, x-cx+radius] = 1
    k = np.asarray(reference["K"])
    eye = np.asarray(reference["world_T_camera"])[:3, 3]
    centre = k[:2, 2] + (np.array(world["origin_m"][:2])-eye[:2])*[1,-1]*k.diagonal()[:2]/distance
    offset = centre - [cx+.5, cy+.5]
    # Minimize observed symmetric difference. A hidden pixel contributes zero.
    signal = 2.*target-front

    def match(deg):
        template = rotate(patch, deg, reshape=False, order=1, prefilter=False)
        scores = fftconvolve(signal, template[::-1, ::-1], mode="same")
        i, j = np.unravel_index(scores.argmax(), scores.shape)
        angle = np.deg2rad(deg)
        c, s = np.cos(angle), np.sin(angle)
        uv = [j+.5, i+.5] + np.array([[c, s], [-s, c]]) @ offset
        xy = world_points(top, [uv], [distance])[0, :2]
        return float(scores[i, j]/count), (float(xy[0]), float(xy[1]), float(angle))

    coarse = [match(d) for d in range(-180, 180, 5)]
    best, pose = max(coarse)
    peak = round(np.rad2deg(pose[2]))
    best, pose = max([max(coarse)] + [match(d) for d in range(peak-4, peak+5)])
    other = max(q for q, p in coarse if np.cos(p[2]-pose[2]) < np.cos(np.deg2rad(20)))
    if best < .70 or best-other < .05:
        raise ValueError("ambiguous registration")
    # Pin only meaningful FFT precision across CPU libraries. Never round state or observations.
    return pose, dict(score=round(best, 12), margin=round(best-other, 12), pixels=count)


@dataclass(frozen=True)
class Start:
    tick: int
    xyz_wxyz: tuple
    twist: tuple
    joints: tuple
    joint_velocity: tuple
    prior_tick: int
    evidence: str
    confidence: tuple

    @property
    def pin(self):
        return digest(asdict(self))


def calibrate(world, rows, at, *, received):
    """B at a stopped command boundary. Reset starts at rest by station contract."""
    current = visible(rows, received, exposure_ms=at)
    if any(k not in current or current[k]["sample_ms"] != at for k in ("top", "encoder")) or at != received:
        raise ValueError("stale or unsynchronized start")
    first = visible(rows, 0)["top"]["packet"]
    camera = current["top"]["packet"]
    encoder = current["encoder"]["packet"]
    (x, y, yaw), quality = register(world, first, camera)
    q = np.asarray(encoder["joint_rad"])
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("invalid encoder")
    prev = at
    velocity = np.zeros(6)
    dq = np.zeros_like(q)
    evidence = [world, first, camera, encoder]
    if at:
        history = visible(rows, received, exposure_ms=at-1)
        if not {"top", "encoder"} <= history.keys():
            raise ValueError("missing velocity history")
        prev = history["top"]["sample_ms"]
        old = history["top"]["packet"]
        prior = history["encoder"]
        gap = at - prior["sample_ms"]
        if at-prev > 150 or gap > 100:
            raise ValueError("stale velocity history")
        (u, v, angle), before = register(world, first, old)
        delta = np.arctan2(np.sin(yaw-angle), np.cos(yaw-angle))
        velocity[[0, 1, 5]] = np.array([x-u, y-v, delta])*1000/(at-prev)
        dq = (q-prior["packet"]["joint_rad"])*1000/gap
        evidence.extend([old, prior, before])
    pose = (x, y, world["origin_m"][2], np.cos(yaw/2), 0., 0., np.sin(yaw/2))
    return Start(at, pose, tuple(velocity), tuple(q), tuple(dq), prev,
                 digest(evidence), tuple(sorted(quality.items())))


def replay(model, path, start, end):
    """Single uninterrupted conditional replay [start.tick, end]. No later starts."""
    import mujoco as mj
    if not start.tick < end < len(path.pose) or model.nq != 14 or model.nuser_geom:
        raise ValueError("expected full replay and valid interval")
    data = mj.MjData(model)
    # MuJoCo free-joint velocities refer to the body frame origin, not inertial COM.
    data.qpos[:7] = start.xyz_wxyz
    data.qvel[:6] = start.twist
    data.qpos[7:] = path.pose[start.tick]
    mj.mj_forward(model, data)
    states = [data.qpos[:7].copy()]
    velocities = [data.qvel[:6].copy()]
    hits = []
    tool = model.geom("tool").id
    for t in range(start.tick, end):
        data.qpos[7:] = path.pose[t]
        data.qvel[6:] = path.velocity[t]
        mj.mj_step(model, data)
        if any(c.dist <= 0 and tool in c.geom for c in data.contact):
            hits.append(t)
        states.append(data.qpos[:7].copy())
        velocities.append(data.qvel[:6].copy())
    if any(w.number for w in data.warning) or not np.isfinite(states).all():
        raise RuntimeError("invalid conditional replay")
    return np.array(states), np.array(velocities), hits
