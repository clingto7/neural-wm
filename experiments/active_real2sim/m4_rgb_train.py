"""One-step visual RL by antithetic policy search in estimated digital cousins."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
from functools import lru_cache
import multiprocessing
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from m4_cousins import Cousins, apply
from m4_package import freeze
from m4_rgb_actor import encode, action
from m4_stroke import commands
from m4_vision import Vision
from m4_world import World, digest


def package(out, boxes, weights):
    src = out/"actor"
    src.mkdir()
    here = Path(__file__).parent
    for name in ("target_client.py", "m4_stroke.py", "m4_rgb_actor.py"):
        shutil.copyfile(here/name, src/("policy.py" if name == "m4_rgb_actor.py" else name))
    (src/"weights").write_text(json.dumps(weights.tolist(), allow_nan=False))
    (src/"world").write_text(json.dumps(boxes, allow_nan=False))
    manifest = dict(entry="policy.py", dependencies=dict(numpy=np.__version__),
                    permissions=["L1"], feedback="closed_loop", agent=None)
    (src/"policy.json").write_text(json.dumps(manifest))
    return freeze(src, out/"actor.zip")


def reward(w, goal):
    # Estimated state is accessible to the training reward, never to the actor.
    body = w.data.body("estimate")
    dist = np.linalg.norm(body.xpos[:2]-goal[:2])
    return -float(dist)/.05


@lru_cache(maxsize=1)
def _world(path):
    # Per-worker, no renderer. Each call resets the complete physical state.
    return World(path)


def rollout(path, meta, pose, choice):
    world = _world(path)
    apply(world.model, meta["values"])
    world.reset(meta["initial_xy_m"]+[0.])
    for cmd in commands(pose, choice):
        if not world.execute(cmd).get("ok"):
            raise RuntimeError("stroke execution failed")
    return reward(world, meta["goal"]), world.data.time


def train(path, out, seed, updates, mode, workers=1):
    if workers < 1:
        raise ValueError("positive worker count required")
    if updates < 1:
        raise ValueError("positive update count required")
    out.mkdir()
    started = perf_counter()
    rng = np.random.default_rng(seed)
    world = World(path)
    boxes = world.saved["world"]["boxes_m"]
    theta = np.zeros(5)
    scale = np.array([.12,.2,.35,.32,.45])
    ctx = (ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
           if workers > 1 else nullcontext())
    with ctx as pool, closing(world), Vision(world, randomize=True) as vision, closing(
            Cousins(path, 4, mode="perturbed", seed=seed, task="region")) as c, (
            out/"training.jsonl").open("x") as log:
        for iteration in range(updates):
            if iteration:
                c.reset()
            directions = rng.standard_normal((4, 5))
            perturb = scale*directions/(1+iteration/8)**.5
            pending = []
            for slot, meta in enumerate(c.metadata):
                world.reset(meta["initial_xy_m"]+[0.])
                vision.reset(meta["seed"])
                frame = vision.capture(meta["goal"], mode, "region")
                pose, features = encode(frame["top"], boxes)
                for sign in (-1, 1):
                    choice = action(theta+sign*perturb[slot], features)
                    job = (path, meta, pose, choice)
                    result = pool.submit(rollout, *job) if pool else rollout(*job)
                    row = dict(iteration=iteration, slot=slot, metadata=meta,
                               visual_pose=pose, features=features.tolist(), sign=sign,
                               theta=theta.tolist(), action=choice.tolist())
                    pending.append((row, result))
            returns = []
            for row, result in pending:
                value, duration = result.result() if pool else result
                row.update(reward=value, sim_s=duration)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                returns.append(value)
            values = np.asarray(returns).reshape(-1, 2)
            diff = (values[:,1]-values[:,0])/max(.1, values.std())
            theta += .32*scale*(diff @ directions)/len(diff)
            theta = np.clip(theta, -1, 1)
            print(iteration, values.mean(), theta, flush=True)
    tag = package(out, boxes, theta)
    result = dict(seed=seed, workers=workers, updates=updates, environments=4, episodes=updates*8,
                  mode=mode, randomized=True, seconds=perf_counter()-started,
                  manifest=digest(path/"manifest.json"), actor=tag,
                  training=digest(out/"training.jsonl"))
    (out/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--updates", type=int, default=16)
    p.add_argument("--mode", choices=["native", "mixed"], default="mixed")
    train(**vars(p.parse_args()))
