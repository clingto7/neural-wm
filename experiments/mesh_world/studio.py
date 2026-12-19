"""Load a frozen reconstruction, simulate a user action, render a matching V2V job."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from belief import ANCHOR
from interventions import Action
from physical import sources
from pipeline import generate
from reconstruct import digest
from stream_replay import trajectory
from tangent import simulator
from video import write_clip

NAMES = ("puck", "wedge", "taper")
PROMPT = "Fixed camera. A single blue object slides on a plain light wooden tabletop, slows down and stops. Natural light. The object keeps its shape."


class Asset:
    def __init__(self, root, name):
        if name not in NAMES:
            raise ValueError(name)
        self.name = name
        fresh = root / "h1" / name
        self.folder = fresh if (fresh / "build.json").exists() else root / "f1" / name
        self.fits = self.folder if self.folder == fresh else root / "g1" / name
        self.b = dict(np.load(self.folder / "cup.npz"))
        self.src = sources(self.folder)
        if (
            self.b["source"] != self.src["observations.npz"]
            or self.b["sam"] != self.src["sam.npz"]
            or self.b["low"] != digest(self.folder / "low.glb")
        ):
            raise ValueError("reconstruction input mismatch")
        self.params = np.stack([trajectory(self.fits, k, self.src) for k in (0, 2)])
        self.sim = simulator(self.b, anchor=ANCHOR)
        self.out = root / "h1" / "clips"

    def trial(self, scene=0, stage=4, mode="push", strength=74, angle=0, arm=0):
        if (
            scene not in (0, 1)
            or stage not in range(5)
            or mode not in ("push", "slide")
            or not (0 <= strength <= 110 and -180 <= angle <= 180 and -30 <= arm <= 30)
        ):
            raise ValueError("action outside range")
        if mode == "slide":
            arm = 0
        theta = np.deg2rad(angle)
        a = Action(
            (strength * 0.01 * np.cos(theta), strength * 0.01 * np.sin(theta)),
            mode == "push",
            arm * 0.001,
        )
        params = self.params[scene, stage, 1]
        t = time.perf_counter()
        q = self.sim(params, a)
        initial = q if stage == 0 else self.sim(self.params[scene, 0, 1], a)
        if not np.isfinite([q, initial]).all():
            raise ValueError("invalid pose")
        info = {
            "asset": self.name,
            "scene": scene,
            "stage": stage,
            "mode": mode,
            "strength": strength,
            "angle": angle,
            "arm": arm,
            "params": params.tolist(),
            "source": self.src,
            "prompt": PROMPT,
        }
        key = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:20]
        return {
            "key": key,
            "info": info,
            "before": initial.tolist(),
            "after": q.tolist(),
            "ms": round(1000 * (time.perf_counter() - t), 2),
        }

    def render(self, result):
        path = self.out / result["key"]
        path.mkdir(parents=True, exist_ok=True)
        if not (path / "generation.json").exists():
            write_clip(
                path,
                self.b,
                np.array(result["after"]),
                result["info"],
                cup=True,
                observations=self.folder / "observations.npz",
                prompt=PROMPT,
            )
            generate(path)
        meta = json.loads((path / "generation.json").read_text())
        if (
            digest(path / "eden.mp4") != meta["output"]
            or digest(path / "proxy.mp4") != meta["proxy"]
        ):
            raise ValueError("wrong recording")
        return path


if __name__ == "__main__":
    asset = Asset(Path(sys.argv[1]), sys.argv[2])
    trial = asset.trial()
    print(trial["key"], trial["info"], flush=True)
    print(asset.render(trial))
