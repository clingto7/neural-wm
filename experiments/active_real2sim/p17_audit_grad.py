"""Recompute raw trajectory convergence and aggregate A5 directional tests."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
import m32


def audit(folder, score):
    folder = Path(folder)
    base = np.load(folder/"base.npz")
    axes = set(m32.NAMES) | {"all", "coupled"}
    rows = [json.loads(line) for line in Path(score).read_text().splitlines() if line.startswith("{")]
    header = rows.pop(0)
    steps = (1e-5, .001, .1)
    if len(rows) != len(axes|{"render"})*45:
        raise ValueError("incomplete direction matrix")
    for i, step in enumerate(steps):
        for t in (10,100,300):
            counts = Counter()
            for name in axes:
                with np.load(folder/(name+".npz")) as d:
                    ad = d["tangent"][t]
                    fd = (d[f"plus{i}"][t]-d[f"minus{i}"][t])/(2*step)
                    diff = np.linalg.norm(ad-fd)
                    norm = max(np.linalg.norm(ad), np.linalg.norm(fd))
                    if not np.isfinite(diff):
                        status = "nonfinite"
                    elif norm < 1e-10:
                        status = "weak"
                    elif diff <= .1*norm:
                        status = "agree"
                    else:
                        status = "mismatch"
                    counts[status] += 1
                    np.testing.assert_array_equal(d["tangent"][0], np.zeros(7))
                    np.testing.assert_array_equal(d["primal"][0], base["pose"][0])
            print("trajectory", step, t, dict(counts))
        for kind in ("pose", "visual", "render"):
            selected = [r for r in rows if r["h"] == step and kind == (
                "render" if r["axis"] == "render" else "pose" if r["channel"] == "pose" else "visual")]
            keys = {(r["axis"], r["ms"], r["channel"]) for r in selected}
            channels = set(header["channels"])
            if kind == "pose":
                channels = {"pose"}
            elif kind == "visual":
                channels.remove("pose")
            if keys != {(a,m,c) for a in ({"render"} if kind == "render" else axes)
                        for m in (100,200,300) for c in channels}:
                raise ValueError("missing direction")
            print(kind, step, dict(Counter(r["status"] for r in selected)),
                  "descent", sum(r["descent"] for r in selected), "/", len(selected))


if __name__ == "__main__":
    audit(*sys.argv[1:])
