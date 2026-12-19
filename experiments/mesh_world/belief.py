"""f1. Keep parameter estimates and the weak local subspace separately."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from calibrate_ad import Study, fit
from physical import STARTS
from reconstruct import digest
from tangent import names, scale

ANCHOR = (-0.12, 0, 0.052)


def com_projector(vertices):
    planes = ConvexHull(vertices).equations
    assert (planes[:, 3] < 0).all()
    idx = [4, 5, 8]

    def project(trial, raw):
        offset = raw[idx]
        ratio = max(1.0, np.max((planes[:, :3] @ offset) / -planes[:, 3]))
        trial[idx] = offset / ratio
        return trial

    return project


def run(root, shard, geometric=False):
    i, k = divmod(shard, 2)
    s = Study(root, anchor=ANCHOR)
    body = np.load(root / "cup.npz")
    assert (
        body["sam"] == digest(root / "sam.npz")
        and body["source"] == s.src["observations.npz"]
    )
    configs = [
        ("joint", "joint", 0.0, 1.0),
        ("svd", "svd", 0.0, 1.0),
        ("zlow", "svd", -0.006, 1.0),
        ("ilow", "svd", 0.0, 0.75),
        ("zhigh", "svd", 0.006, 1.0),
        ("ihigh", "svd", 0.0, 1.25),
    ]
    project = None
    if geometric:
        configs = [("inside", "svd", 0.0, 1.0)]
        project = com_projector(body["local_vertices"])
    for label, method, z, inertia in configs:
        row = fit(s, i, STARTS[k], method, z, inertia, project)
        _, g, _ = s.evaluate(np.array(row["x"]), i, True)
        _, w, v = np.linalg.svd(g.reshape(-1, 9), full_matrices=False)
        weak = v[w < 0.03 * w[0]]
        row.update(
            source=s.src,
            anchor=ANCHOR,
            names=names,
            scale=scale.tolist(),
            singular=w.tolist(),
            weak_projector=(weak.T @ weak).tolist(),
        )
        print(root.name, shard, label, row["loss"], row["x"], len(weak), flush=True)
        (root / f"fit-{shard}-{label}.json").write_text(
            json.dumps(row, allow_nan=False)
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), "--inside" in sys.argv)
