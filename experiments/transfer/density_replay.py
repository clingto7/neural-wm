"""Render three autonomous density variants for the previously inspected torus pair."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from experiments.dynamics.model import load_response
from experiments.dynamics.physics import graph, step
from experiments.dynamics.replay import Replay
from experiments.dynamics.scene import load_scene
from experiments.transfer.evaluate import CHECKPOINT


def render(root, path):
    torch.set_num_threads(1)
    pair = [1, 3]
    counts = [256, 512, 1024]
    scenes = [load_scene(root / "validation/movi_123.npz", n, root / "meshes") for n in counts]
    states = [s.state(72) for s in scenes]
    response = load_response(CHECKPOINT)
    camera_graph = graph(scenes[0].bodies, states[0], scenes[0].margin, scenes[0].gravity)
    video = Replay(path, camera_graph, pair, 10, "movi_123", 80)
    try:
        for frame in range(72, 121):
            panels = []
            for i, (n, scene, state) in enumerate(zip(counts, scenes, states)):
                truth = scene.state(frame)
                error = np.linalg.norm((state.position - truth.position)[pair], axis=1).mean()
                rotation = Rotation.from_quat(state.quaternion[pair]).inv() * Rotation.from_quat(truth.quaternion[pair])
                g = graph(scene.bodies, state, scene.margin, scene.gravity)
                panels.append((f"{n} points/body", g, state, error, rotation.magnitude().mean()))
                if frame < 120:
                    states[i] = step(scene.bodies, state, scene.dt, response, scene.gravity, scene.margin)
            video.draw(frame, panels)
    finally:
        video.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.data, args.output)
