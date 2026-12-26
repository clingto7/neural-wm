"""A4 predeclared development checks. Use --native for a lightweight asset audit."""
import json
from pathlib import Path
import sys
import time

import numpy as np
from p17_full import checked_model, build, inputs
from p17_window import calibrate, replay
from p17_window_check import load

# Development tolerances for the same asset, not accuracy thresholds against observation.
LIMITS = dict(position_m=.001, angle_rad=.025, onset_ms=5, disagreement=.05, time_s=1e-9)


def metrics(ref, direct, pose, contact, times):
    if not np.isfinite(pose).all() or not np.isfinite(times).all():
        raise ValueError("nonfinite MJX")
    np.testing.assert_array_equal(ref[0], pose[0])
    angle = 2*np.arccos(np.clip(abs(np.sum(pose[:, 3:]*ref[:, 3:], axis=1)), 0, 1))
    both = direct.any() and contact.any()
    onset = abs(int(direct.argmax())-int(contact.argmax())) if both else (
        0 if not direct.any() and not contact.any() else len(direct))
    result = dict(position_m=float(np.linalg.norm(pose[:, :3]-ref[:, :3], axis=1).max()),
                  angle_rad=float(angle.max()), onset_ms=onset,
                  disagreement=float(np.mean(direct != contact)),
                  time_s=float(abs(times-.001*np.arange(1, len(times)+1)).max()))
    return dict(result, failed=[k for k in LIMITS if result[k] > LIMITS[k]])


def stable(q):
    if (not np.isfinite(q).all() or np.max(np.abs(q[:, :3])) > 2
            or np.max(abs(np.linalg.norm(q[:, 3:], axis=1)-1)) > 1e-6):
        raise ValueError("unstable estimated object")


def response(saved, start, path, sim, forward, out):
    import m32
    from mujoco import mjx
    u = inputs(path, start, start.tick+100)

    def evaluate(world):
        q, _, _ = forward(world, np.asarray(start.xyz_wxyz), np.asarray(start.twist), u)
        q = np.asarray(q)
        stable(q)
        np.testing.assert_array_equal(q[0], start.xyz_wxyz)
        return q

    base = evaluate(sim)
    np.testing.assert_allclose(evaluate(sim), base, atol=1e-10, rtol=0)
    candidates = {}
    for key in m32.NAMES:
        change = (.02 if key == "mass" else .001 if key in m32.COM else
                  1e-6 if key in m32.INERTIA else .05)
        value = saved["belief"]["values"][key] + change
        belief = m32.update(saved["belief"], {key:value})
        q = evaluate(mjx.put_model(checked_model(dict(saved, belief=belief))))
        candidates[key] = q
        delta = float(np.max(np.abs(q-base)))
        print(json.dumps(dict(key=key, change=change, max_abs_pose_delta=delta)), flush=True)
    np.savez(out/"response.npz", base=base, **candidates)
    if not any(np.max(abs(candidates[k]-base)) > 1e-9 for k in m32.CONTACT):
        raise ValueError("no contact response")
    if not any(np.max(abs(candidates[k]-base)) > 1e-9 for k in m32.COM):
        raise ValueError("no COM response")


def run(root, out, native=False):
    data, video, path = load(root)
    saved = data["saved"]
    m = checked_model(saved)
    out = Path(out)
    out.mkdir()
    print("full", m.ngeom, m.npair, LIMITS, flush=True)
    if not native:
        import jax
        if not jax.config.x64_enabled:
            raise ValueError("JAX_ENABLE_X64=1 required")
        print(jax.devices(), flush=True)
        sim, forward = build(m)
        forward = jax.jit(forward)
    warnings = []
    for t, end in [(0, 1500), (1500, 2800), (2800, 3800)]:
        start = calibrate(saved["world"], data["rows"]+video, t, received=t)
        ref, _, hits = replay(m, path, start, end)
        direct = np.isin(np.arange(t, end), hits)
        if (t == 0 and hits) or (t and not hits):
            raise ValueError("unexpected native contacts")
        print("window", t, start.pin, len(hits), flush=True)
        np.savez(out/f"native-{t}.npz", ref=ref, direct=direct)
        if native:
            continue
        begin = time.monotonic()
        q, contact, times = map(np.asarray, forward(sim, np.asarray(start.xyz_wxyz),
                                                   np.asarray(start.twist), inputs(path, start, end)))
        np.savez(out/f"mjx-{t}.npz", pose=q, contact=contact, times=times)
        row = metrics(ref, direct, q, contact, times)
        print(json.dumps(dict(row, start_ms=t, elapsed=time.monotonic()-begin)), flush=True)
        if row["time_s"] > LIMITS["time_s"] or np.any(np.diff(times) <= 0):
            raise ValueError("solver clock")
        stable(q)
        warnings.extend(row["failed"])
    if not native:
        print("parity warnings", warnings, flush=True)
        response(saved, start, path, sim, forward, out)


if __name__ == "__main__":
    run(*sys.argv[1:3], native="--native" in sys.argv)
