"""Score frozen fits on separate pushes. This process owns evaluation labels."""
import json
import sys
import numpy as np
from protocol import FRAMES
from replay import Estimate
from target import Target
from check import errors
from visual import register, TopFace, observed

# Frozen before first visual evaluation. Neither used in the pose development run.
HELD_OUT = {"right_fast": (.046, .016, 73), "left_slow": (-.026, .038, 117)}


def main(path):
    with open(path) as f:
        fits = [json.loads(line) for line in f if line.startswith("{")]
    if len(fits) != 2 or [r["start"] for r in fits] != [.15, .45]:
        raise ValueError("expected both frozen fits")
    target = Target(.25)
    try:
        for name, action in HELD_OUT.items():
            target.reset()
            clip, truth, _ = target._record(action)
            sim, render = Estimate(register(clip)), TopFace(clip)
            ref = observed(clip.rgb)
            def score(mu):
                import torch
                _, q = sim.replay(clip.motion, mu)
                pred = render(torch.tensor(q[FRAMES], device="cuda", dtype=torch.float32))
                return dict(**errors(q, truth), contrast_mse=(ref-pred).square().mean().item())
            for row in fits:
                print(json.dumps(dict(test=name, start=row["start"], estimate=row["estimate"],
                                      before=score(row["start"]), after=score(row["estimate"])),
                                 allow_nan=False), flush=True)
    finally:
        target.close()


if __name__ == "__main__":
    main(sys.argv[1])
