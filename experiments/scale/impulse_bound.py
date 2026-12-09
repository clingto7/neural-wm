"""Check the attainable impulse directions for the one-edge movi_4 collision."""
import csv
from pathlib import Path

import numpy as np
from experiments.dynamics.model import load_response
from experiments.dynamics.physics import graph, step
from experiments.dynamics.scene import DATA, load_scene


def main():
    scene = load_scene(DATA / "scenes/test/movi_4.npz", 128)
    state, target = scene.state(31), scene.state(32)
    g = graph(scene.bodies, state, scene.margin, scene.gravity)
    edge, = np.flatnonzero((g.owner[g.i] == 0) & (g.owner[g.j] == 2))
    impulse = scene.bodies[2].mass * (target.velocity[2] - state.velocity[2] - scene.gravity*scene.dt)
    normal = g.normal[edge]
    slip = g.rel_velocity[edge] - normal * np.dot(normal, g.rel_velocity[edge])
    slip /= np.linalg.norm(slip)
    target_normal = normal @ impulse
    target_slip = slip @ impulse
    # Decoder enforces |J_slip| <= J_normal. Project onto this half-space,
    # relaxing every other constraint to give a lower bound on 3D vector error.
    min_error = max(0., abs(target_slip)-target_normal) / np.sqrt(2.)
    print(f"target magnitude {np.linalg.norm(impulse):.6f} N s, normal {target_normal:.6f}, "
          f"slip {target_slip:.6f}; lower bound on pair vector error {min_error:.6f} N s")


def trace_pair():
    scene = load_scene(DATA / "scenes/test/movi_4.npz", 128)
    results = Path(__file__).resolve().parent / "results"
    response = load_response(results / "full/best.pt")
    state = scene.state(23)
    with (results / "movi_4-impulses.csv").open("w") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["frame", "reference_net_body2_Ns", "predicted_pair_edges", "predicted_pair_Ns"])
        for frame in range(23, 71):
            dv = scene.state(frame+1).velocity[2] - scene.state(frame).velocity[2]
            target = scene.bodies[2].mass * (dv - scene.gravity*scene.dt)

            def record(bodies, predicted, candidates, dt):
                impulses = response(bodies, predicted, candidates, dt)
                pair = (candidates.owner[candidates.i] == 0) & (candidates.owner[candidates.j] == 2)
                writer.writerow([frame, np.linalg.norm(target), int(pair.sum()),
                                 np.linalg.norm(impulses[pair].sum(axis=0))])
                return impulses

            state = step(scene.bodies, state, scene.dt, record, scene.gravity, scene.margin)


if __name__ == "__main__":
    main()
    trace_pair()
