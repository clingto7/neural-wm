"""Fit edge impulses using net rigid-state changes, then reload for a held-out rollout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from . import physics
from .metrics import state_errors
from .model import CHECKPOINT, LocalImpulseGNN, features, load_response, tensor
from .scene import DATA, load_scene

CONFIG = Path(__file__).with_name("training.json")


def frames(scene, impact):
    a = scene.arrays
    dv = np.diff(a["velocities"], axis=0) - scene.gravity * scene.dt
    signal = np.max(np.linalg.norm(dv, axis=2), axis=1)
    # Outcomes select training windows only, after the official scene split.
    events = np.argsort(-signal, kind="stable")[:24]
    chosen = set(range(0, len(signal), 14)) | {int(impact)}
    for t in [*events, impact]:
        chosen.update((int(t)-1, int(t), int(t)+1))
    return sorted(t for t in chosen if 0 <= t < len(signal))


def sample(scene, frame):
    s, target = scene.state(frame), scene.state(frame + 1)
    b = scene.bodies
    g = physics.graph(b, s, scene.margin, scene.gravity)
    if not len(g.i):
        return None
    ids = np.stack((g.owner[g.i], g.owner[g.j]))
    active = np.unique(ids)
    active = active[np.isfinite([b[k].mass for k in active])]
    # Restrict loss to mobile bodies incident to at least one candidate.
    # Static support still receives the equal and opposite impulse.
    rot = Rotation.from_quat(s.quaternion).as_matrix()
    next_rot = Rotation.from_quat(target.quaternion).as_matrix()
    local = np.stack([body.inertia for body in b])
    inertia = rot @ local @ rot.transpose(0, 2, 1)
    new_inertia = next_rot @ local @ next_rot.transpose(0, 2, 1)
    angular = ((new_inertia @ target.omega[..., None]) -
               (inertia @ s.omega[..., None]))[..., 0]
    inverse = np.linalg.inv(inertia)
    return (features(b, s, g), torch.from_numpy(ids), tensor(g.point - s.position[ids]),
            tensor([[1 / body.mass] for body in b]), tensor(inverse),
            tensor(target.velocity - s.velocity - scene.gravity * scene.dt),
            tensor(np.einsum("bij,bj->bi", inverse, angular)), torch.from_numpy(active))


def batch_loss(model, samples, angular_weight):
    node, idx, edge, basis, scale = zip(*(s[0] for s in samples))
    offsets = np.cumsum([0] + [len(n) for n in node[:-1]])
    x = model(torch.cat(node), torch.cat([ij + o for ij, o in zip(idx, offsets)], dim=1),
              torch.cat(edge), torch.cat(basis), torch.cat(scale))
    ids, arm, mass, inertia, dv, dw, active = zip(*(s[1:] for s in samples))
    offsets = np.cumsum([0] + [len(m) for m in mass[:-1]])
    i, j = torch.cat([ij + o for ij, o in zip(ids, offsets)], dim=1)
    active = torch.cat([a + o for a, o in zip(active, offsets)])
    arm_i, arm_j = torch.cat(arm, dim=1)
    dv = torch.cat(dv)
    momentum = torch.zeros_like(dv).index_add(0, i, -x).index_add(0, j, x)
    torque = torch.zeros_like(dv).index_add(0, i, torch.cross(arm_i, -x, dim=1))
    torque = torque.index_add(0, j, torch.cross(arm_j, x, dim=1))
    err_v = (momentum * torch.cat(mass) - dv)[active]
    err_w = (torch.bmm(torch.cat(inertia), torque[:, :, None]).squeeze(2) - torch.cat(dw))[active]
    return err_v.square().mean() + angular_weight * err_w.square().mean()


def train(cfg, manifest, output):
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    model = LocalImpulseGNN(cfg["width"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    samples = []
    for row in manifest["scenes"]:
        if row["split"] != "train":
            continue
        scene = load_scene(DATA / row["path"], cfg["count"])
        chosen = frames(scene, row["impact_frame"])
        usable = [s for t in chosen if (s := sample(scene, t)) is not None]
        print(row["scene"], "sampled", len(chosen), "with_edges", len(usable), flush=True)
        samples.extend(usable)
    for epoch in range(cfg["epochs"]):
        order = rng.permutation(len(samples))
        losses = []
        for start in range(0, len(order), cfg["batch_size"]):
            batch = [samples[k] for k in order[start:start+cfg["batch_size"]]]
            optimizer.zero_grad()
            loss = batch_loss(model, batch, cfg["angular_weight"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
            losses.append(loss.item())
        if epoch in (0, cfg["epochs"]-1) or (epoch+1) % 5 == 0:
            print("epoch", epoch+1, "mean batch loss", np.mean(losses), flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    torch.save(dict(state_dict=model.state_dict(), width=cfg["width"], dt=scene.dt,
                    revision=manifest["revision"]), output)
    print("checkpoint sha256", hashlib.sha256(output.read_bytes()).hexdigest())


def evaluate(cfg, manifest, checkpoint):
    row = next(r for r in manifest["scenes"] if r["split"] == "validation")
    scene = load_scene(DATA / row["path"], cfg["count"])
    first, last = row["impact_frame"]-6, row["impact_frame"]+30
    for name, response in [("GNN", load_response(checkpoint)), ("analytical", physics.analytical)]:
        trajectory = physics.rollout(scene.bodies, scene.state(first), scene.dt,
                                     (last-first)*scene.dt, response, scene.gravity, scene.margin)
        errors = [state_errors(s, scene.state(t), row["pair"])
                  for t, s in enumerate(trajectory[1:], first+1)]
        print(json.dumps(dict(scene=row["scene"], pair=row["pair"], first=first, last=last,
                              method=name, mean={k: float(np.mean([e[k] for e in errors]))
                                                 for k in errors[0]})))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fit", "evaluate"])
    parser.add_argument("--weights", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text())
    manifest = json.loads((DATA / "manifest.json").read_text())
    torch.set_num_threads(cfg["threads"])
    if args.command == "fit":
        train(cfg, manifest, args.weights)
    else:
        evaluate(cfg, manifest, args.weights)


if __name__ == "__main__":
    main()
