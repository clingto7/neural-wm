"""Frozen-parameter replay. Compare friction cones on new directions."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import score
from matrix import body, engine
from reconstruct import digest
from world import MATERIALS, bullet


def main(root, group=None, backend="cuda"):
    b = body(root, group or "A1")
    if group:
        data = json.loads((root / f"{group}-{backend}-scores.json").read_text())
        if group.startswith("B") and data["geometry"] != digest(root / "body.npz"):
            raise ValueError("stale geometry")
        groups = [
            {"reference": mu, "rows": rows}
            for mu, rows in zip(MATERIALS, data["rows"], strict=True)
        ]
        filename = f"{group}-{backend}-directions.json"
    else:
        groups = json.loads((root / "scores.json").read_text())
        filename = "directions.json"
    actions = {
        f"{angle}deg": 0.82 * np.array([np.cos(t), np.sin(t)])
        for angle in (15, 35, 60, 110, 145, 205, 250, 315)
        for t in [np.deg2rad(angle)]
    }
    sims = {c: engine(b, cone=c) for c in ("pyramidal", "elliptic")}
    out = []
    for clip in groups:
        mu = clip["reference"]
        refs = {a: bullet(mu, v) for a, v in actions.items()}
        for row in clip["rows"]:
            if row["method"] not in ("default", "joint", "analytic"):
                continue
            for cone, sim in sims.items():
                scores = {
                    a: score(sim(row["mu"], v), refs[a], b["half"], b["floor"])
                    for a, v in actions.items()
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
    (root / filename).write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--group", choices=["A1", "A2", "B1", "B2"])
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    main(args.root, args.group, args.backend)
