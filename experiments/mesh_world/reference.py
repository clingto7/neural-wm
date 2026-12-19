"""Post-hoc reference diagnostics. Do not select fits on these actions."""

import json
import sys
from pathlib import Path

import numpy as np

from cone import held_out
from matrix import body, engine
from world import ACTIONS, FPS, MATERIALS, N, bullet


def run(root):
    for mu in MATERIALS:
        np.testing.assert_array_equal(
            bullet(mu, ACTIONS["train"]), np.load(root / f"poses-{mu}.npy")
        )
    sim = engine(body(root, "B2"), "elliptic")
    rows = []
    for mu in MATERIALS:
        for name, v in held_out():
            speed = np.linalg.norm(v)
            u = v / speed
            t = np.minimum(np.arange(N) / FPS, speed / (mu * 9.81))
            ideal = (speed * t - 0.5 * 9.81 * mu * t**2)[:, None] * u
            pred = sim(mu, v)
            for hz in (240, 960):
                for slab in (False, True):
                    q = bullet(mu, v, hz=hz, slab=slab)
                    delta = q[:, :2] - q[0, :2]
                    rows.append(
                        {
                            "mu": mu,
                            "action": name,
                            "hz": hz,
                            "slab": slab,
                            "cross_cm": 100 * abs(delta[-1] @ [-u[1], u[0]]),
                            "ideal_xy_cm": 100
                            * np.sqrt(np.mean(np.sum((delta - ideal) ** 2, axis=1))),
                            "mjx_xyz_cm": 100
                            * np.sqrt(
                                np.mean(np.sum((pred[:, :3] - q[:, :3]) ** 2, axis=1))
                            ),
                        }
                    )
    for hz in (240, 960):
        for slab in (False, True):
            subset = [r for r in rows if r["hz"] == hz and r["slab"] == slab]
            print(
                hz,
                slab,
                {
                    k: np.mean([r[k] for r in subset]).item()
                    for k in ("cross_cm", "ideal_xy_cm", "mjx_xyz_cm")
                },
            )
    (root / "cone-reference.json").write_text(
        json.dumps(rows, allow_nan=False, indent=2)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
