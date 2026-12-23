"""Offline evaluator for the 4145d18 PIN-WM Push-T paired reproduction (#41).

Input contains evaluator-only PyBullet poses. Never expose it to a policy.
Use the sealed.json digest recorded BEFORE generating the held split.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


A = [-.006, .04]
B = [.05, -.025]
HELD = dict(left=[-.011, .062], diagonal=[.006, .016],
            down=[.05, -.015], oblique=[.042, -.034])
ARMS = dict(single=["a", "a"], repeat=["a", "repeat"], paired=["a", "b"])
DESIGN = dict(arms=ARMS, a=A, b=B, blind=HELD, steps=64,
              seeds=[0, 1, 2], frames_per_update=12)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def errors(ref, pred):
    """Framewise position norm (mm), shortest SO(3) distance (degrees)."""
    poses = np.asarray([ref, pred], dtype=float)
    require(poses.shape == (2, 32, 7) and np.isfinite(poses).all(), "poses")
    xyz, q = poses[:, :, :3], poses[:, :, 3:]
    norms = np.linalg.norm(q, axis=-1)
    require(np.allclose(norms, 1, atol=.001), "non-unit quaternion")
    cos = np.sum(q[0]*q[1], axis=1) / (norms[0]*norms[1])
    mm = np.linalg.norm(xyz[0]-xyz[1], axis=1) * 1000
    deg = np.degrees(2*np.arccos(np.clip(abs(cos), 0, 1)))
    return mm, deg


def verify_materials(state):
    require(len(state["active"]) == len(state["raw"]) == 3, "material count")
    for index, (raw, active) in enumerate(zip(state["raw"], state["active"])):
        require(raw["body_id"] == active["body_id"] == index, "body order")
        expected = dict(mass=max(.1, raw["mass"]),
                        inertia=np.diag(np.maximum(.001, raw["inertia"])))
        for key in ("friction_coefficient", "restitution"):
            expected[key] = 1/(1+np.exp(-raw[key]))
        for key, value in expected.items():
            got = np.asarray(active[key])
            require(got.shape == np.shape(value) and np.isfinite(got).all()
                    and np.allclose(got, value, atol=1e-7), key)
    plane, obj, tool = state["active"]
    return {name: {k: obj[k]*other[k] for k in ("friction_coefficient", "restitution")}
            for name, other in [("table", plane), ("tool", tool)]}


def audit(root, seal):
    files = {}

    def read(rel):
        raw = (root / rel).read_bytes()
        files[rel] = digest(raw)
        if rel.endswith(".jsonl"):
            return [json.loads(row) for row in raw.splitlines()]
        return json.loads(raw)

    sealed = read("sealed.json")
    require(files["sealed.json"] == seal, "seal mismatch")
    require(set(sealed) == {f"{s}-{a}" for s in DESIGN["seeds"] for a in ARMS}, "runs")
    design = read("design.json")
    require(all(design[k] == v for k, v in DESIGN.items()), "design")
    rgb = design["rgb_sha256"]
    require(rgb["a"] == rgb["repeat"] != rgb["b"], "paired RGB")
    reference = {}
    for name, goal in {"../train": A, "repeat": A, "b": B, **HELD}.items():
        video = read(f"{name}/video_data.json")
        require(video["ee_goal_position"] == goal and
                video["ee_init_position"] == [.05]*3, f"action {name}")
        count = 12 if name in ("repeat", "b") else 32
        times = [d["time"] for d in video["image_datas"]]
        require(len(video["pose_datas"]) == count and len(times) == count + 1 and
                np.allclose(times, np.r_[np.arange(count), -1]/24), "video clock")
        if name in HELD:
            reference[name] = video["pose_datas"]


    runs = {}
    for seed in DESIGN["seeds"]:
        start = read(f"{seed}-single/start.json")
        for arm, order in ARMS.items():
            name = f"{seed}-{arm}"
            require(read(f"{name}/start.json") == start, name + " unpaired")
            state = read(f"{name}/end.json")
            require(files[f"{name}/end.json"] == sealed[name], name + " end")
            trace = read(f"{name}/steps.jsonl")
            require(len(trace) == 64 and trace[0]["raw"] == start["raw"], name + " start")
            for step, row in enumerate(trace):
                require(row["video"] == order[step % 2] and row["step"] == step
                        and np.isfinite([row["grad_norm"], row["loss"]]).all(),
                        f"{name} step {step}")
            scores = {}
            for action, ref in reference.items():
                result = read(f"{name}/{action}.json")
                require(result["sha256"] == sealed[name], name + " prediction")
                mm, deg = errors(ref, result["poses"])
                summary = dict(rmse_mm=float(np.sqrt(np.mean(mm**2))),
                               mae_deg=float(deg.mean()), end_mm=float(mm[-1]))
                for key, value in summary.items():
                    require(np.isscalar(result[key]) and
                            np.isclose(result[key], value, atol=1e-5, rtol=1e-7),
                            f"{name} {action} {key}")
                scores[action] = dict(**summary, mm=mm.tolist(), deg=deg.tolist())
            loss = read(f"{name}/loss.json")
            require(set(loss) == {"a", "repeat", "b"}
                    and np.isfinite(list(loss.values())).all(), name + " loss")
            runs[name] = dict(state=state, contacts=verify_materials(state),
                              training_loss=loss, scores=scores)
    means = {arm: {k: float(np.mean([runs[f"{s}-{arm}"]["scores"][a][k]
                                    for s in DESIGN["seeds"] for a in HELD]))
                   for k in ("rmse_mm", "mae_deg", "end_mm")} for arm in ARMS}
    return dict(archive_sha256=digest(json.dumps(files, sort_keys=True).encode()),
                design=design, sha256=files, runs=runs, means=means,
                frame_hz=24, physics_hz=240, held_frames=list(range(32)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired", type=Path)
    parser.add_argument("seal", help="pre-evaluation SHA-256 of sealed.json")
    args = parser.parse_args()
    print(json.dumps(audit(args.paired, args.seal), allow_nan=False))
