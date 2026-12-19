"""g1. Online updates read a single demonstration, without replay."""

import json
import sys
from pathlib import Path

import numpy as np

from belief import ANCHOR, com_projector
from calibrate_ad import Study
from physical import TRAIN
from tangent import base, hi, lo, scale

ORDERS = ((0, 1, 2, 3), (3, 2, 1, 0))
SEEDS = {
    "plain": (1.0, 1.0, 0.0),
    "memory": (1.0, 1.0, 0.0),
    "light": (0.75, 0.75, -0.006),
    "heavy": (1.25, 1.25, 0.006),
}


def linearize(r, J):
    A = J.reshape(-1, 9)
    u, w, v = np.linalg.svd(A, full_matrices=False)
    w = np.where(w >= 0.03 * w[0], w, 0.0)
    return (v.T * w**2) @ v, v.T @ (w * (u.T @ r.ravel()))


def candidate(x, delta, project):
    if project is None:
        return np.clip(x + delta, lo, hi)
    y = x + delta
    # Positive parameters use an asinh retraction, identity derivative at zero.
    y[:4] = x[:4] * np.exp(np.arcsinh(delta[:4] / x[:4]))
    return project(y, y)


def update(study, a, target, x, H, project=None):
    def evaluate(y, grad=False):
        return study.residual(y, (a,), target, grad)

    old = x.copy()

    def cost(y, r):
        delta = (y - old) / scale
        return float(np.sum(r**2) + delta @ H @ delta)

    for _ in range(6):
        r, J, _ = evaluate(x, True)
        B, g = linearize(r, J)
        step = -np.linalg.solve(H + B + 0.01 * np.eye(9), g + H @ ((x - old) / scale))
        step /= max(1.0, np.linalg.norm(step))
        best = cost(x, r)
        new = x
        for rate in (1.0, 0.4, 0.1):
            y = candidate(x, rate * scale * step, project)
            c = cost(y, evaluate(y))
            if c < best:
                best, new = c, y
        if new is x:
            break
        x = new
    r, J, _ = evaluate(x, True)
    B, _ = linearize(r, J)
    return x, H + B, float(np.sum(r**2) / r.shape[1])


def run(root, output, shard, legacy=False):
    scene, order = divmod(shard, 2)
    s = Study(root, anchor=ANCHOR)
    project = (
        None if legacy else com_projector(np.load(root / "cup.npz")["local_vertices"])
    )
    states = {}
    for key, seed in SEEDS.items():
        x = base.copy()
        x[[1, 2, 8]] = seed
        states[key] = [x, np.zeros((9, 9)), 0.0]
    trace = []
    for clip in ORDERS[order]:
        target = s.obs[scene, clip : clip + 1]
        rows = {}
        for key, (x, H, total) in states.items():
            x, H, loss = update(s, TRAIN[clip], target, x, H, project)
            if key == "plain":
                H *= 0
            states[key] = [x, H, total + loss]
            rows[key] = {
                "x": x.tolist(),
                "penalty": H.tolist(),
                "loss": loss,
                "score": total + loss,
            }
        winner = min(("memory", "light", "heavy"), key=lambda k: rows[k]["score"])
        trace.append({"clip": clip, "rows": rows, "winner": winner})
        print(root.name, shard, clip, winner, rows["memory"]["x"][:2], flush=True)
    out = {
        "domain": "box" if legacy else "positive-hull",
        "scene": scene,
        "trace": trace,
        "source": s.src,
        "anchor": ANCHOR,
    }
    output.mkdir(exist_ok=True, parents=True)
    (output / f"{shard}.json").write_text(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        int(sys.argv[3]),
        "--legacy-box" in sys.argv,
    )
