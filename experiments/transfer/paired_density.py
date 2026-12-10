"""Matched-budget single- versus dual-density fine-tuning, then frozen MOVi-B validation."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.data.fetch import REV
from experiments.dynamics.evaluate import write_csv
from experiments.dynamics.model import LocalImpulseGNN, load_response
from experiments.dynamics.scene import load_scene
from experiments.dynamics.train import batch_loss, sample
from experiments.scale.evaluate import impulse
from experiments.transfer.density import RESULTS, read_original
from experiments.transfer.evaluate import CHECKPOINT, rollout

COUNTS = (512, 1024)


def verified_scene(root, row, count):
    path = root / row.get("path", f"validation/{row['scene']}.npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"source mismatch {path}")
    return load_scene(path, count, root / "meshes")


def train(root, out):
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["config"] == "movi_a" and manifest["revision"] == REV
    records = [r for r in manifest["scenes"] if r["split"] == "train" and r["row"] < 32]
    assert len(records) == 32
    scenes = {(r["row"], n): verified_scene(root, r, n) for r in records for n in COUNTS}
    @lru_cache(maxsize=24)
    def get(row, frame, n):
        return sample(scenes[row, n], frame)
    rng = np.random.default_rng(20261210)
    keys = [(r["row"], e["frame"]) for r in records for e in r["events"]]
    schedule = []
    while len(schedule) < 120:
        row, frame = keys[rng.integers(len(keys))]
        if len(schedule) % 2:
            frame = max(0, frame - 1)
        if all(get(row, frame, n) is not None for n in COUNTS):
            schedule.append((row, frame))
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    for mode, counts in (("single", (512, 512)), ("dual", COUNTS)):
        model = LocalImpulseGNN(checkpoint["width"])
        model.load_state_dict(checkpoint["state_dict"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        for row, frame in schedule:
            optimizer.zero_grad()
            loss = sum(batch_loss(model, [get(row, frame, n)], .04) for n in counts) / 2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
        torch.save(dict(state_dict=model.state_dict(), width=checkpoint["width"], dt=1/240),
                   out / f"{mode}.pt")


def evaluate(root, out):
    manifest = json.loads((RESULTS / "source.json").read_text())
    records = {r["scene"]: r for r in manifest["scenes"]}
    windows = {(r["scene"], r["frame"], r["pair"]) for r in read_original("rollouts.csv")}
    events = defaultdict(list)
    for r in read_original("events.csv"):
        events[r["scene"]].append(r)
    networks = {mode: load_response(out / f"{mode}.pt") for mode in ("single", "dual")}
    impacts, trajectories = [], []
    for name, rows in events.items():
        for n in COUNTS:
            scene = verified_scene(root, records[name], n)
            for r in rows:
                frame = int(r["frame"])
                ids = list(map(int, r["pair"].split(",")))
                for mode, network in networks.items():
                    key = dict(scene=name, frame=frame, pair=r["pair"], count=n, mode=mode)
                    obs = impulse(scene, frame, ids, network)
                    impacts.append(dict(**key, **obs))
                    if (name, r["frame"], r["pair"]) in windows:
                        trajectories.append(dict(**key, **rollout(scene, frame, ids, network)))
    write_csv(out / "paired-events.csv", impacts)
    write_csv(out / "paired-rollouts.csv", trajectories)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("a_data", "b_data", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    train(args.a_data, args.output)
    evaluate(args.b_data, args.output)
