"""Same-solver diagnostic. No reference trajectory enters the optimizer."""

import json
import sys
from pathlib import Path

import torch

from fit import box_mask, fit
from world import ACTIONS, INITIAL, MATERIALS, simulator


def run(root):
    sim = simulator()
    trials = []
    for mu in MATERIALS:
        q = torch.tensor(sim(mu, ACTIONS["train"]))
        mask = (box_mask(q) > 0.5).double()
        for start in INITIAL:
            result = fit(sim, mask, "joint", start)
            print(mu, start, result["mu"], result["status"])
            trials.append(dict(reference=mu, start=start, **result))
    (root / "inversion.json").write_text(json.dumps(trials, allow_nan=False, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
