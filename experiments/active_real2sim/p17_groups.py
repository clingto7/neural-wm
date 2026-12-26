"""Private training interventions. Inputs and outputs stay outside the public pipeline."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from p17_grad import parameters, SCALE
from p17_learn import fit, setup, WINDOWS
from p17_window import calibrate
from p17_window_check import load


def orient(theta, angle):
    result = np.array(theta)
    r = Rotation.from_euler("z", angle).as_matrix()
    result[1:4] = r @ theta[1:4]
    i = np.asarray(theta[4:10])[[[0,3,4],[3,1,5],[4,5,2]]]
    tensor = r @ i @ r.T
    result[4:10] = tensor[[0,1,2,0,0,1],[0,1,2,1,2,2]]
    return result


def truth(g):
    tensor = np.array(g["inertia"])
    return np.r_[g["mass"],g["com"],tensor[[0,1,2,0,0,1],[0,1,2,1,2,2]],
                 g["friction"],0.,.35,0.]


def collision(saved, g):
    new = copy.deepcopy(saved)
    world = new["world"]
    world["origin_m"][2] = g["table"]
    world["table"].update(top_m=g["table"], support_m=g["bounds"])
    world["boxes_m"] = g["boxes"]
    return new


def boundary(public, g, exact, geometry):
    if exact:
        public = replace(public, **{k:tuple(v) for k,v in g["starts"][str(public.tick)].items()})
    angle = (int(geometry)-int(exact))*g["yaw"]
    if not angle:
        return public
    q = Rotation.from_quat(np.roll(public.xyz_wxyz[3:], -1))
    delta = Rotation.from_euler("z", angle)
    r = np.roll((q*delta).as_quat(), 1)
    w = delta.inv().apply(public.twist[3:])
    return replace(public, xyz_wxyz=(*public.xyz_wxyz[:3], *r), twist=(*public.twist[:3], *w))


def run(root, private, out):
    data, video, path = load(root)
    saved = data["saved"]
    g = json.loads(Path(private).read_text())
    out = Path(out)
    out.mkdir()
    starts = [calibrate(saved["world"], data["rows"]+video, t, received=t) for t,_ in WINDOWS]
    for name, exact, geometry, learn in (("T-T", True, True, True), ("P-T", False, True, True),
                                          ("T-E", True, False, False), ("carry", False, False, True)):
        begin = time.monotonic()
        model = collision(saved, g) if geometry else saved
        frozen = [boundary(s, g, exact, geometry) for s in starts]
        angle = g["yaw"] if geometry else 0.
        evaluate = setup(model, video, path, frozen, observation_world=saved["world"],
                         yaw=angle, carry=name=="carry")
        x = orient(parameters(saved), -angle)
        with (out/(name+".jsonl")).open("x") as f:
            def record(r):
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
            record(dict(pins=[s.pin for s in frozen], initial=x.tolist(), scale=SCALE.tolist()))
            if name != "carry":
                gold = orient(truth(g), g["yaw"]-angle)
                record(dict(mapped_truth=gold.tolist(), loss=evaluate(gold)))
            if learn:
                record(fit(evaluate, x, list(range(14)), 2, record))
        print(name, time.monotonic()-begin, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
