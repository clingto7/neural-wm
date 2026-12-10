"""Frozen A model on official B validation, with within-scene pair stratification."""
import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import torch

from experiments.data.fetch import REV
from experiments.dynamics.scene import load_scene, mesh
from experiments.dynamics.evaluate import write_csv
from experiments.dynamics.model import load_response
from experiments.dynamics.physics import step
from experiments.scale.data import bottom_heights, events
from experiments.scale.evaluate import impulse

CHECKPOINT = Path(__file__).resolve().parents[1] / "budget/results/w96/best.pt"
FAMILIAR = {"cube", "sphere", "cylinder"}


def geometry_gate(scene, lookup, network):
    """Cull separated swept hulls along their face normals. Keep floor response unchanged."""
    geometry = []
    for shape, size in zip(scene.arrays["shape"], scene.arrays["size"]):
        vertices = lookup(shape)[0] * size
        hull = ConvexHull(vertices)
        axes = np.unique(hull.equations[:, :3].round(9), axis=0)
        geometry.append((vertices[hull.vertices], axes))

    def response(bodies, state, graph, dt):
        predicted = network(bodies, state, graph, dt)
        a, b = graph.owner[graph.i], graph.owner[graph.j]
        mobile = b < len(geometry)
        rotations = Rotation.from_quat(state.quaternion).as_matrix()
        for i, j in np.unique(np.stack((a[mobile], b[mobile]), axis=1), axis=0):
            axes = np.vstack([geometry[k][1] @ rotations[k].T for k in (i, j)])
            bounds = []
            for k in (i, j):
                arms = geometry[k][0] @ rotations[k].T
                points = arms + state.position[k]
                end = points + dt * (state.velocity[k] + np.cross(state.omega[k], arms))
                projected = np.einsum("vi,ai->va", np.vstack((points, end)), axes)
                bounds.append((projected.min(axis=0), projected.max(axis=0)))
            (lo, hi), (lo2, hi2) = bounds
            if np.any(np.maximum(lo2-hi, lo-hi2) > 1e-8):
                predicted[(a == i) & (b == j)] = 0
        return predicted
    return response


def rollout(scene, event, ids, response):
    state = scene.state(event-8)
    positions, rotations = [], []
    at_event = {}
    def measured(bodies, state, graph, dt):
        impulses = response(bodies, state, graph, dt)
        mask = (graph.owner[graph.i] == ids[0]) & (graph.owner[graph.j] == ids[1])
        at_event.update(predicted_edges=int(mask.sum()),
                        predicted_impulse=float(np.linalg.norm(impulses[mask].sum(axis=0))))
        return impulses
    for frame in range(event-8, event+40):
        state = step(scene.bodies, state, scene.dt, measured if frame == event else response,
                     scene.gravity, scene.margin)
        truth = scene.state(frame+1)
        positions.append(np.linalg.norm((state.position-truth.position)[ids], axis=1).mean())
        delta = Rotation.from_quat(state.quaternion[ids]).inv() * Rotation.from_quat(truth.quaternion[ids])
        rotations.append(delta.magnitude().mean())
    return dict(mean_cm=100*np.mean(positions), mean_rotation_rad=np.mean(rotations), **at_event)


def main(root, output):
    torch.set_num_threads(1)
    manifest = json.loads((root / "manifest.json").read_text())
    config = manifest["config"]
    if manifest["revision"] != REV or config not in ("movi_a", "movi_b"):
        raise ValueError("unexpected data source")
    if config == "movi_a":
        manifest["scenes"] = [r for r in manifest["scenes"] if r["split"] == "validation"]
        manifest["meshes"] = manifest["mesh_sha256"]
    elif manifest["split"] != "validation":
        raise ValueError("expected validation split")
    assert [r["row"] for r in manifest["scenes"]] == list(range(120))
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == "b249bc29c3f142d150fda43a22d1e96f8814c5db708c51979ef6ab69b6f643ed"
    mesh_dir = root / "meshes"
    for shape, sha in manifest["meshes"].items():
        assert hashlib.sha256((mesh_dir / f"{shape}.obj").read_bytes()).hexdigest() == sha
    lookup = partial(mesh, directory=mesh_dir)
    network = load_response(CHECKPOINT)
    event_rows, trajectories = [], []
    for r in manifest["scenes"]:
        path = root / r.get("path", f"validation/{r['scene']}.npz")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
        scene = load_scene(path, 128, mesh_dir)
        gate = geometry_gate(scene, lookup, network)
        data = scene.arrays
        candidates = events(data, bottom_heights(data, lookup), lookup)
        seen = set()
        for item in candidates:
            t, ids = item["frame"], item["pair"]
            shapes = data["shape"][ids]
            group = "familiar" if set(shapes) <= FAMILIAR else "novel"
            info = dict(config=config,split="validation",scene=r["scene"],frame=t,
                        pair=",".join(map(str,ids)),shapes=",".join(shapes),group=group)
            for mode, response in (("original",network),("gate",gate)):
                obs = impulse(scene,t,ids,response)
                row = dict(**info,mode=mode,edges=obs["edges"],J=obs["gt_j_Ns"],
                           prediction=obs["pred_pair_j_Ns"],vector_error=obs["pair_vector_Ns"],
                           quiet_previous=False,early=False)
                if t>0:
                    prev=impulse(scene,t-1,ids,response)
                    row["quiet_previous"]=prev["gt_j_Ns"]<=.3
                    row["early"]=row["quiet_previous"] and prev["pred_pair_j_Ns"]>.3
                event_rows.append(row)
                if group not in seen and 8<=t<=439:
                    trajectories.append(dict(**info,mode=mode,**rollout(scene,t,ids,response)))
            if 8<=t<=439: seen.add(group)
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/"events.csv",event_rows)
    write_csv(output/"rollouts.csv",trajectories)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.data,args.output)
