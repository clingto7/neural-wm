"""M0.3 perturbation study. Run capture, fit and evaluate as separate processes."""
from pathlib import Path
from dataclasses import replace
import argparse
import json
import numpy as np
from protocol import DEV, FRAMES, SIZE, load_episode

ACTIONS = {"train": DEV["straight"], "east": (.043, .03, 79), "west": (-.032, .022, 112)}
CONDITIONS = ("clean", "noise", "bias")
STARTS = (.15, .45)
SEED = 20261221


def capture(root):
    from target import Target
    root.mkdir(exist_ok=False)
    (root / "public").mkdir()
    for i, (mu, dx, yaw) in enumerate((m, x, a) for m in (.25, .18, .38)
                                     for x, a in [(0., 0.), (.006, 8.)]):
        target = Target(mu)
        try:
            for name, action in ACTIONS.items():
                target.reset()
                a = np.deg2rad(yaw) / 2
                target._data.qpos[2:] = [dx, 0, .02, np.cos(a), 0, 0, np.sin(a)]
                clip, truth, penetration = target._record(action)
                clip.save(root / "public" / f"{i}-{name}.npz")
                np.savez(root / f"private-{i}-{name}.npz", q=truth, mu=mu,
                         penetration=penetration)
        finally:
            target.close()


def inputs(public, i, name, condition, render=None):
    from visual import register
    clip = load_episode(public / f"{i}-{name}.npz")
    if condition == "noise":
        rng = np.random.default_rng([SEED, i, list(ACTIONS).index(name)])
        noisy = .9*clip.rgb + rng.normal(0, 8, clip.rgb.shape)
        clip = replace(clip, rgb=np.clip(np.rint(noisy), 0, 255).astype(np.uint8))
    pose = register(clip)
    if condition in ("bias", "refine"):
        pose[0] += .004
        a = np.arctan2(pose[6], pose[3]) + np.deg2rad(3.)/2
        pose[[3, 6]] = np.cos(a), np.sin(a)
    if condition == "refine":
        from refine import refine
        pose = refine(clip, pose, render)
    return clip, pose


def calibrate(public, output, conditions=CONDITIONS):
    from replay import Estimate
    from visual import fit, TopFace
    engine = Estimate()
    render = TopFace(load_episode(public / "0-train.npz"))
    with output.open("x") as f:
        for i in range(6):
            for condition in conditions:
                clip, pose = inputs(public, i, "train", condition, render)
                for start in STARTS:
                    result = fit(clip, start, engine=engine, pose0=pose, render=render)
                    row = dict(case=i, condition=condition, **result)
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                print(i, condition, flush=True)


def demo_file(i, c, name):
    return ("" if i == 0 else f"case{i}-") + f"{c}-{name}.npz"


def display(renderer, m, d, clip, q):
    """Render the predicted states with identical optics. No simulation steps."""
    import mujoco as mj
    images = []
    for t in FRAMES:
        d.qpos[:2] = clip.motion.xy[t]
        d.qpos[2:] = q[t]
        mj.mj_forward(m, d)
        renderer.update_scene(d, camera="top")
        images.append(renderer.render().copy())
    return np.stack(images)


def evaluate(root, repair=False):
    import torch
    import mujoco as mj
    from scene import model, initial
    from replay import Estimate
    from check import errors
    from visual import TopFace, observed
    conditions = ("refine",) if repair else CONDITIONS
    source = "repair.jsonl" if repair else "fits.jsonl"
    dest = "recheck.jsonl" if repair else "scores.jsonl"
    rows = [json.loads(s) for s in (root/source).read_text().splitlines()]
    assert [(r["case"], r["condition"], r["start"]) for r in rows] == [
        (i, c, x) for i in range(6) for c in conditions for x in STARTS]
    engine = Estimate()
    render = TopFace(load_episode(root/"public/0-train.npz"))
    m = model(.25)
    d = initial(m)
    with mj.Renderer(m, height=SIZE, width=SIZE) as camera, (root/dest).open("x") as f:
        for row in rows:
            i, c = row["case"], row["condition"]
            demo = (i == 0 or i == 5) and row["start"] == .45
            for name in ACTIONS:
                if name == "train" and not demo:
                    continue
                clip, pose = inputs(root/"public", i, name, c, render)
                with np.load(root/f"private-{i}-{name}.npz") as private:
                    truth = private["q"]
                    mu = float(private["mu"])
                    penetration = float(private["penetration"])
                if name == "train":
                    pose = np.asarray(row["pose"])
                sim = engine.at_pose(pose)
                ref = observed(clip.rgb).cpu().numpy()
                data = dict(rgb=clip.rgb, ref=ref)
                metrics = {}
                for key in ("start", "estimate"):
                    _, q = sim.replay(clip.motion, row[key])
                    pred = render(torch.tensor(q[FRAMES], device="cuda", dtype=torch.float32))
                    pred = pred.cpu().numpy()
                    metrics[key] = dict(**errors(q, truth), mse=float(np.mean((pred-ref)**2)))
                    if demo:
                        data[key] = display(camera, m, d, clip, q)
                        data[key+"_mask"] = pred
                        data[key+"_mm"] = 1000*np.linalg.norm(q[FRAMES,:3]-truth[FRAMES,:3], axis=1)
                if demo:
                    np.savez_compressed(root/demo_file(i, c, name), **data)
                record = dict(row, action=name, truth=mu, metrics=metrics,
                              penetration_mm=1000*penetration,
                              init_mm=1000*float(np.linalg.norm(pose[:3]-truth[0,:3])))
                print(json.dumps(record, allow_nan=False), file=f, flush=True)
            print(i, c, row["start"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("capture", "fit", "evaluate", "repair", "recheck"))
    p.add_argument("root", type=Path)
    args = p.parse_args()
    if args.stage == "capture":
        capture(args.root)
    elif args.stage == "fit":
        calibrate(args.root/"public", args.root/"fits.jsonl")
    elif args.stage == "repair":
        calibrate(args.root/"public", args.root/"repair.jsonl", ("refine",))
    else:
        evaluate(args.root, repair=args.stage == "recheck")
