"""Isolated MJX 4.1.0 elliptic contact study for the color B2 run."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from evaluate import score
from fit import fit
from matrix import Raster, body, engine
from reconstruct import digest
from world import ACTIONS, INITIAL, MATERIALS, bullet


def guarded(sim):
    # During tracing only, assign zero tangent to zero-length solver norms.
    import jax.numpy as jnp
    from mujoco.mjx._src import solver

    class NormGuard:
        def __getattr__(self, key):
            return getattr(jnp, key)

        @staticmethod
        def sqrt(x):
            return jnp.where(x == 0, 0.0, jnp.sqrt(jnp.where(x == 0, 1.0, x)))

    def run(mu, action, grad=False):
        if not grad:
            return sim(mu, action)
        with patch.object(solver, "jp", NormGuard()):
            return sim(mu, action, True)

    return run


def difference(sim, h=1e-4):
    def run(mu, action, grad=False):
        q = sim(mu, action)
        if not grad:
            return q
        return q, (sim(mu + h, action) - sim(mu - h, action)) / (2 * h)

    return run


def diagnose(b):
    # Separate instance so no JIT cache can reuse the unguarded derivative.
    original = engine(b, "elliptic")
    safe = guarded(engine(b, "elliptic"))
    action = ACTIONS["train"]
    checks = []
    for mu in (*INITIAL, 0.07, 0.18, 0.32, 0.5):
        _, old = original(mu, action, True)
        q, j = safe(mu, action, True)
        np.testing.assert_allclose(q, original(mu, action), atol=1e-7, rtol=0)
        if not np.isfinite(j).all():
            raise FloatingPointError(mu)
        errors = {}
        for h in (1e-4, 1e-5, 1e-6):
            _, fd = difference(original, h)(mu, action, True)
            errors[str(h)] = float(
                np.linalg.norm((j - fd)[:, :3]) / np.linalg.norm(fd[:, :3])
            )
        checks.append(
            {
                "mu": mu,
                "raw_invalid_frames": np.where(~np.isfinite(old).all(1))[0].tolist(),
                "max_delta": float(abs(q - original(mu, action)).max()),
                "relative_xyz": errors,
            }
        )
        print(checks[-1])
    return safe, checks


def inputs(root):
    return {f: digest(root / f) for f in ("observations.npz", "sam.npz", "body.npz")}


def train(root):
    if version("mujoco-mjx") != "4.1.0":
        raise RuntimeError("guard audited only for MJX 4.1.0")
    b = body(root, "B2")
    source = inputs(root)
    sam = np.load(root / "sam.npz")
    if sam["source"] != source["observations.npz"]:
        raise ValueError("SAM source mismatch")
    safe, checks = diagnose(b)
    render = Raster(b)
    rows = []
    for i, arr in enumerate(sam["mask"]):
        mask = torch.tensor(arr, dtype=torch.float64)
        for start in INITIAL:
            for name, sim in (("guard", safe), ("fd", difference(safe))):
                result = fit(sim, mask, "joint", start, render)
                print(i, start, name, result["mu"], result["status"])
                rows.append(dict(clip=i, start=start, method=name, **result))
    (root / "cone-fit.json").write_text(
        json.dumps(
            {"source": source, "checks": checks, "rows": rows},
            allow_nan=False,
            indent=2,
        )
    )


def held_out():
    for speed in (0.72, 1.04):
        for deg in range(10, 360, 30):
            t = np.deg2rad(deg)
            yield f"{speed}-{deg}", speed * np.array([np.cos(t), np.sin(t)])


def evaluate(root):
    data = json.loads((root / "cone-fit.json").read_text())
    base = json.loads((root / "B2-cuda.json").read_text())
    source = inputs(root)
    if data["source"] != source or (
        base["source"],
        base["geometry"],
        base["masks"],
    ) != (source["observations.npz"], source["body.npz"], source["sam.npz"]):
        raise ValueError("stale inputs")
    b = body(root, "B2")
    sims = {cone: engine(b, cone) for cone in ("pyramidal", "elliptic")}
    actions = dict(held_out())
    actions.update({k: v for k, v in ACTIONS.items() if k != "train"})
    rows = []
    for i, mu in enumerate(MATERIALS):
        refs = {k: bullet(mu, v) for k, v in actions.items()}
        for start in INITIAL:
            (old,) = [
                r["mu"]
                for r in base["rows"][i]
                if r["method"] == "joint" and r["start"] == start
            ]
            params = {"frozen": old, "default": start, "oracle": mu}
            for method in ("guard", "fd"):
                (params[method],) = [
                    r["mu"]
                    for r in data["rows"]
                    if r["clip"] == i and r["start"] == start and r["method"] == method
                ]
            for name, value in params.items():
                for cone, sim in sims.items():
                    tests = {
                        k: score(sim(value, v), refs[k], b["half"], b["floor"])
                        for k, v in actions.items()
                    }
                    rows.append(
                        {
                            "method": name,
                            "reference": mu,
                            "start": start,
                            "mu": value,
                            "cone": cone,
                            "test": tests,
                        }
                    )
    for cone in sims:
        for name in ("default", "oracle", "frozen", "guard", "fd"):
            group = [r for r in rows if r["method"] == name and r["cone"] == cone]
            print(
                cone,
                name,
                *(
                    round(
                        float(
                            np.mean([r["test"][k]["cm"] for r in group for k in keys])
                        ),
                        4,
                    )
                    for keys in (
                        list(dict(held_out())),
                        ["slow", "fast", "side", "diagonal"],
                        ["diagonal"],
                        ["still"],
                    )
                ),
            )
    (root / "cone-scores.json").write_text(
        json.dumps(
            {
                "source": source,
                "fit": digest(root / "cone-fit.json"),
                "base": digest(root / "B2-cuda.json"),
                "actions": {k: list(v) for k, v in actions.items()},
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "score"])
    p.add_argument("root", type=Path)
    args = p.parse_args()
    (train if args.stage == "fit" else evaluate)(args.root)
