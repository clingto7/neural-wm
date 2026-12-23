"""Public Region imitation actor. No simulator, teacher or object truth."""
import json
from pathlib import Path
import sys

import numpy as np

from m4_rgb_actor import encode
from m4_stroke import commands


def decide(weights, features):
    rows = np.asarray(weights)
    d2 = np.sum((rows[:,:2]-features)**2,axis=1)
    near = rows[np.argsort(d2)[:5]]
    if np.mean(near[:,2]) > .5:
        return None
    return np.mean(near[near[:,2]==0,3:],axis=0)


def main():
    weights = json.loads(Path("weights").read_text())
    boxes = json.loads(Path("world").read_text())
    pending, strokes = [], 0
    horizon = 2 if any(r[2] for r in weights) else 1
    for line in sys.stdin:
        packet = json.loads(line)
        if packet["task"]["task"] != "region":
            raise ValueError("Region only")
        if not pending and strokes < horizon:
            ob = packet["observation"]
            top = ob["top"] if "top" in ob else ob["samples"]["top"][-1]
            pose, features = encode(top,boxes)
            action = decide(weights,features)
            if action is not None and top["time_s"] < 8.:
                pending = commands(pose,action)
                strokes += 1
        reply = pending.pop(0) if pending else dict(op="end_attempt", reason="stopped")
        print(json.dumps(reply, allow_nan=False),flush=True)


if __name__ == "__main__":
    main()
