"""Frozen local contact response on the original Webots tabletop push."""
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from experiments.dynamics.controls import initial
from experiments.dynamics.model import load_response
from experiments.dynamics.physics import Body, step
from experiments.transfer.evaluate import CHECKPOINT

ROOT = Path(__file__).parent
DT = 1 / 240
MASS = .4
SIDE = .18


def simulate(local, push=True):
    cube = local["means"][local["instance_id"] == 2]
    table = local["means"][local["instance_id"] == 1]
    top = table[np.isclose(table[:, 2], .04)] - [0, 0, .04]
    inertia = MASS * SIDE**2 / 6
    bodies = [Body(cube, .013, MASS, np.eye(3)*inertia, .5, 0.),
              Body(top, .027, np.inf, np.eye(3), .5, 0., plane=True)]
    state = initial([[-.27, 0, .88], [0, 0, .79]], np.zeros((2, 3)))
    response = load_response(CHECKPOINT)
    positions, rotations = [state.position[0].copy()], [state.quaternion[0].copy()]
    impulses = []
    def measured(bodies, state, graph, dt):
        edge = response(bodies, state, graph, dt)
        impulses.append(-edge.sum(axis=0))
        return edge
    for i in range(int(np.ceil(1.888 / DT))):
        # Original controller: world-frame force and offset, 57..68 at 8 ms.
        overlap = max(0., min((i+1)*DT, .552) - max(i*DT, .456))
        if push and overlap:
            j = overlap * np.array([9., .6, 0.])
            state.velocity[0] += j / MASS
            state.omega[0] += np.cross([0., .055, 0.], j) / inertia
        state = step(bodies, state, DT, measured, margin=0.)
        positions.append(state.position[0].copy())
        rotations.append(state.quaternion[0].copy())
    return np.array(positions), np.array(rotations), np.array(impulses)


def main():
    torch.set_num_threads(1)
    local = np.load(ROOT / "data/body_local_splats.npz")
    ref = np.load(ROOT / "data/webots.npz")
    pos, quat, impulses = simulate(local)
    rest, _, _ = simulate(local, push=False)
    assert np.isfinite(pos).all() and np.isfinite(quat).all() and np.isfinite(rest).all()
    assert np.allclose(np.linalg.norm(quat, axis=1), 1.) and np.any(impulses[:, 2] > 0)
    # Score the closest 240 Hz step to each recorded Webots timestamp.
    index = np.rint(ref["time"] / DT).astype(int)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "prediction.npz", position=pos, quaternion=quat,
                        contact_impulse_Ns=impulses, dt=DT, still_position=rest)
    arms = local["means"][local["instance_id"] == 2]
    rot = Rotation.from_quat(quat).as_matrix()
    world = np.einsum("ni,tji->tnj", arms, rot) + pos[:, None, :]
    # Measure penetration only while the whole cube footprint is over the finite tabletop.
    over_table = np.all(np.abs(world[:, :, :2]) <= [.70, .45], axis=(1, 2))
    bottom = world[over_table, :, 2].min()
    leaves = np.flatnonzero(np.abs(pos[:, 0]) > .70)
    metrics = dict(cube_splats=len(arms), table_splats=int(np.sum(local["instance_id"]==1)),
                   frames=len(index), duration_s=float(ref["time"][-1]),
                   webots_travel_cm=100*np.linalg.norm(ref["position"][-1,:2]-[-.27,0]),
                   gnn_travel_cm=100*np.linalg.norm(pos[index[-1],:2]-[-.27,0]),
                   mean_center_error_cm=100*np.linalg.norm(pos[index]-ref["position"],axis=1).mean(),
                   max_over_table_penetration_cm=100*max(0., .79-bottom),
                   center_exits_table_x_s=float(leaves[0]*DT) if len(leaves) else None,
                   no_push_max_center_drift_cm=100*np.linalg.norm(rest-rest[0],axis=1).max())
    (out / "metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(metrics)


if __name__ == "__main__":
    main()
