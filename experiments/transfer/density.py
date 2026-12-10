"""Paired frozen-weight density sweep on MOVi-B validation."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import torch

from experiments.dynamics.evaluate import write_csv
from experiments.dynamics.model import load_response
from experiments.dynamics.scene import load_scene
from experiments.scale.evaluate import impulse
from experiments.transfer.evaluate import CHECKPOINT, rollout

RESULTS = Path(__file__).parent / "results"


def read_original(filename):
    with (RESULTS / filename).open() as stream:
        return [r for r in csv.DictReader(stream) if r["mode"] == "original"]


def run(root, output):
    torch.set_num_threads(1)
    manifest = json.loads((RESULTS / "source.json").read_text())
    hashes = {r["scene"]: r["sha256"] for r in manifest["scenes"]}
    for shape, expected in manifest["meshes"].items():
        assert hashlib.sha256((root / "meshes" / f"{shape}.obj").read_bytes()).hexdigest() == expected
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == "b249bc29c3f142d150fda43a22d1e96f8814c5db708c51979ef6ab69b6f643ed"
    network = load_response(CHECKPOINT)
    events = defaultdict(list)
    for r in read_original("events.csv"):
        events[r["scene"]].append(r)
    windows = {(r["scene"], r["frame"], r["pair"]) for r in read_original("rollouts.csv")}
    observations, trajectories = [], []
    for name, records in events.items():
        path = root / "validation" / f"{name}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name]
        for count in (128, 256, 512, 1024):
            scene = load_scene(path, count, root / "meshes")
            for r in records:
                frame = int(r["frame"])
                ids = list(map(int, r["pair"].split(",")))
                key = {k: r[k] for k in ("scene", "group", "frame", "pair")}
                obs = impulse(scene, frame, ids, network)
                if count == 128:
                    assert abs(obs["pair_vector_Ns"] - float(r["vector_error"])) < 1e-5
                observations.append(dict(**key, count=count, **obs))
                if (name, r["frame"], r["pair"]) in windows:
                    start = perf_counter()
                    metrics = rollout(scene, frame, ids, network)
                    trajectories.append(dict(**key, count=count, **metrics,
                                             elapsed_s=perf_counter() - start))
    output.mkdir(exist_ok=True, parents=True)
    write_csv(output / "density-events.csv", observations)
    write_csv(output / "density-rollouts.csv", trajectories)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.data, args.output)
