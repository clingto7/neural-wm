"""Export an autonomous MOVi-A rollout from a selected initial frame."""
import argparse
from pathlib import Path

import numpy as np

from .physics import analytical, rollout
from .scene import load_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--frame", type=int, required=True, help="zero-based initial frame")
    parser.add_argument("--steps", type=int, required=True, help="observation intervals at scene frame rate")
    parser.add_argument("--method", choices=("analytical", "gnn"), required=True)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scene = load_scene(args.scene, args.count)
    if not 0 <= args.frame < len(scene.arrays["positions"]):
        parser.error("initial frame outside recorded scene")
    response = analytical
    if args.method == "gnn":
        from .model import load_response
        response = load_response()
    states = rollout(scene.bodies, scene.state(args.frame), scene.dt, scene.dt * args.steps,
                     response, scene.gravity, scene.margin)
    # Convert solver arrays back to the dataset's wxyz order and omit the static table.
    q = np.stack([s.quaternion[:-1] for s in states])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, positions=[s.position[:-1] for s in states],
                        quaternions=q[..., [3, 0, 1, 2]], velocities=[s.velocity[:-1] for s in states],
                        angular_velocities=[s.omega[:-1] for s in states],
                        first_frame=args.frame, dt=scene.dt, method=args.method)


if __name__ == "__main__":
    main()
