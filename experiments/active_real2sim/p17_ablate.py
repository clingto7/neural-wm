"""Diagnostic variants only. Neither relaxed scores nor changed assets pass A4."""
import json
from pathlib import Path
import sys
from m51_replay import model_source

import jax
import mujoco as mj
import numpy as np

from p17_full import checked_model, build, inputs
from p17_full_check import metrics
from p17_window import calibrate, replay
from p17_window_check import load


def variant(m, mode, out):
    if mode == "strict":
        m.opt.tolerance = 1e-12
        m.opt.ls_tolerance = 1e-5
        return m
    if mode == "plane":
        # Recompile from exact model values via MuJoCo spec, not rounded saved XML.
        spec = mj.MjSpec.from_file(str(out/"asset.xml"))
        table = spec.geom("table")
        table.type = mj.mjtGeom.mjGEOM_PLANE
        table.pos[2] += table.size[2]
        return spec.compile()
    raise ValueError(mode)


def run(root, out, mode):
    data, video, path = load(root)
    saved = data["saved"]
    baseline = checked_model(saved)
    out = Path(out)
    out.mkdir()
    (out/"asset.xml").write_text(model_source(saved, full=True))
    m = variant(baseline, mode, out)
    sim, forward = build(m)
    forward = jax.jit(forward)
    for t, end in [(2800, 3800), (1500, 2800), (0, 1500)]:
        start = calibrate(saved["world"], data["rows"]+video, t, received=t)
        ref, _, hits = replay(m, path, start, end)
        direct = np.isin(np.arange(t, end), hits)
        q, contact, times = map(np.asarray, forward(sim, np.asarray(start.xyz_wxyz),
                                                   np.asarray(start.twist), inputs(path, start, end)))
        np.savez(out/f"{t}.npz", ref=ref, direct=direct, pose=q, contact=contact, times=times)
        row = metrics(ref, direct, q, contact, times)
        print(json.dumps(dict(row, mode=mode, start_ms=t)), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
