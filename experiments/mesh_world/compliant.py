"""Normal compliance from mask motion. Independent contacts, no angular dynamics."""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from scipy.optimize import least_squares

from reconstruct import digest

jax.config.update("jax_enable_x64", True)
INIT = np.array([800.0, 25.0])


def motion(log_params, gap, normal):
    k, c = j.exp(log_params)
    gravity = j.array([0.0, 0.0, -9.81])
    g = gravity @ normal
    dt = 1 / 960

    def step(state, _):
        h, v, x, u = state
        gate = jax.nn.sigmoid(-h / 0.0008)
        f = j.maximum(0.0, -k * h - c * v) * gate
        v = v + dt * (g + f)
        u = (u + dt) * (1 - gate)
        new = (h + dt * v, v, x + dt * u, u)
        return new, j.array([new[0], new[2]])

    _, q = jax.lax.scan(step, (gap, 0.0, 0.0, 0.0), None, length=960)
    q = j.vstack([j.array([gap, 0.0]), q])
    return q[:, 0], q[:, 1, None] * (gravity - normal * g)


def deform(vertices, normal, gap, q, frames):
    h, slip = q
    height = vertices @ normal
    rel = (height - height.min()) / j.ptp(height)
    z = h[frames, None]
    delta = j.maximum(z, 0) - gap + j.minimum(z, 0) * rel
    return vertices[None] + slip[frames, None, :] + delta[:, :, None] * normal


def fit(root, path):
    b = np.load(path / "body.npz")
    track = np.load(path / "sam.npz")
    assert b["source"] == digest(path / "sam.npz") and track["source"] == digest(
        root / "observations.npz"
    )
    obs = np.load(root / "observations.npz")
    xyz, n = b["xyz"], b["normal"]
    gap = float((xyz @ n).min() - b["d"])
    boxes = []
    for mask in track["mask"][0]:
        p = np.argwhere(mask)[:, ::-1]
        boxes.append(np.r_[p.min(0), p.max(0)])
    boxes = np.array(boxes, dtype=float)
    boxes -= boxes[:1].copy()
    cam, k, eye = obs["camera"], obs["k"], obs["eye"]

    def points(x, frames):
        # Resolve only initial interpenetration. No snap to a plane from above.
        return deform(
            xyz - min(gap, 0) * n, n, max(gap, 0), motion(x, max(gap, 0), n), frames
        )

    def residual(x):
        pts = points(x, j.arange(31) * 32)
        q = (pts - eye) @ cam.T @ k.T
        uv = q[:, :, :2] / q[:, :, 2:]
        bbox = j.concatenate([uv.min(1), uv.max(1)], axis=1)
        return (bbox - bbox[:1] - boxes).ravel()

    fn = jax.jit(residual)
    jac = jax.jit(jax.jacfwd(residual))
    start = np.log(INIT)
    initial = np.asarray(fn(start))
    # With no measured motion, do not claim a compliance observation.
    moving = np.max(np.abs(boxes)) > 3
    x = start
    if moving:
        fit = least_squares(
            lambda v: np.asarray(fn(v)),
            start,
            jac=lambda v: np.asarray(jac(v)),
            max_nfev=35,
            loss="soft_l1",
            f_scale=2.0,
        )
        x = fit.x
    q = np.asarray(points(x, j.arange(25) * 40))
    assert np.isfinite(q).all()
    np.savez(
        path / "poses.npz",
        xyz=q,
        prior=np.asarray(points(start, j.arange(25) * 40)),
        faces=b["faces"],
    )
    data = {
        "gap_m": gap,
        "updated": bool(moving),
        "k_per_mass": float(np.exp(x[0])),
        "c_per_mass": float(np.exp(x[1])),
        "initial_px": float(np.sqrt(np.mean(initial**2))),
        "final_px": float(np.sqrt(np.mean(np.asarray(fn(x)) ** 2))),
        "min_gap_m": float(motion(x, max(gap, 0), n)[0].min()),
    }
    print(path.name, data, flush=True)
    (path / "fit.json").write_text(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for path in sorted(root.glob("entity-*")):
        fit(root, path)
