"""Frozen-parameter replay. Compare friction cones on new directions."""

import json
import sys
from pathlib import Path

import numpy as np

from evaluate import score
from world import bullet, simulator


def main(root):
    groups = json.loads((root / "scores.json").read_text())
    actions = {
        f"{angle}deg": 0.82 * np.array([np.cos(t), np.sin(t)])
        for angle in (15, 35, 60, 110, 145, 205, 250, 315)
        for t in [np.deg2rad(angle)]
    }
    sims = {c: simulator(cone=c) for c in ("pyramidal", "elliptic")}
    out = []
    for group in groups:
        mu = group["reference"]
        refs = {a: bullet(mu, v) for a, v in actions.items()}
        for row in group["rows"]:
            if row["method"] not in ("default", "joint", "analytic"):
                continue
            for cone, sim in sims.items():
                scores = {
                    a: score(sim(row["mu"], v), refs[a]) for a, v in actions.items()
                }
                err = np.mean([s["cm"] for s in scores.values()])
                print(mu, row["method"], row.get("start"), cone, round(err, 4))
                out.append(
                    {
                        "reference": mu,
                        "method": row["method"],
                        "start": row.get("start"),
                        "mu": row["mu"],
                        "cone": cone,
                        "cm": err,
                        "actions": scores,
                    }
                )
    (root / "directions.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
