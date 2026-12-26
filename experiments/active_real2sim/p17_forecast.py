"""Forecast from a frozen public scene, reset packet and incoming commands only."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import m32
from p17_preview import preview
from p17_window import calibrate, digest


def public(root):
    root = Path(root)
    data = json.loads((root/"public.json").read_text())
    video = json.loads((root/"top.json").read_text())
    saved = data["saved"]
    start = calibrate(saved["world"], [data["rows"][0], video[0]], 0, received=0)
    return saved, start


def forecast(saved, start, x, commands):
    belief = m32.update(saved["belief"], dict(zip(m32.NAMES, x, strict=True)))
    pred = preview(dict(saved, belief=belief), start, commands, os.environ["M4_PANDA"])
    xy = np.array(pred["states"])[:,7:9]
    if len(xy) != 3801:
        raise ValueError("short preview")
    return dict(xy=xy.tolist(), pin=start.pin, theta=list(x), commands=digest(commands))


def seal(root, fit, actions, dest):
    saved, start = public(root)
    result = json.loads(Path(fit).read_text().splitlines()[-1])
    cases = json.loads(Path(actions).read_text())
    methods = {"frozen":result["initial"], "public":result["final"]}
    vectors = {"frozen":json.loads(Path(fit).read_text().splitlines()[0])["initial"],
               "public":result["theta"]}
    output = {key:dict(loss=methods[key], cases=[forecast(saved,start,x,c) for c in cases])
              for key,x in vectors.items()}
    with open(dest,"x") as f:
        json.dump(output,f,allow_nan=False)
    print(digest(output))


if __name__ == "__main__":
    seal(*sys.argv[1:])
