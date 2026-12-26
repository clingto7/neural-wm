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
    failed = []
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
        failed.extend(row["failed"])
    if failed:
        raise SystemExit(f"A4 outside tolerances: {failed}")


if __name__ == "__main__":
    run(*sys.argv[1:3], native="--native" in sys.argv)
