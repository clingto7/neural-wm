"""One effective table-friction step from public M5.1 encoder and top RGB-D logs."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

import m32
import m51_replay as replay
from target_client import decode_camera

KEY = "table_friction"


def _read(directory):
    root = Path(directory)
    data = json.loads((root/"public.json").read_text())
    path = replay.motion(data["rows"], os.environ["M4_PANDA"])
    video = json.loads((root/"top.json").read_text())
    frames = {}
    for row in video:
        top = row["top"]
        tick = round(top["time_s"]*1000)
        if not 0 <= tick <= row["frame"] or tick in frames:
            raise ValueError("invalid exposure")
        frames[tick] = top
    if 0 not in frames:
        raise ValueError("missing reset")
    return data, path, frames


def _video_id(frames):
    digest = hashlib.sha256()
    for tick in sorted(frames):
        for channel in ("rgb", "depth_m"):
            digest.update(frames[tick][channel]["data"].encode("ascii"))
    return digest.hexdigest()


def _view(world, top):
    import torch

    rgb, depth = decode_camera(top)
    height = max(b[5] for b in world.get("display_m", world["boxes_m"]))
    plane = top["world_T_camera"][2][3]-world["origin_m"][2]
    dz = plane-depth
    valid = (depth > 0) & (dz < height+.012) & np.isfinite(depth)
    mask = valid & (abs(dz-height) < .012) & (np.linalg.norm(rgb-world["rgb"], axis=2) < 65)
    if mask.sum() < 12:
        raise ValueError("insufficient visible surface")
    # Average premultiplied color and relief over visible pixels in 4x4 blocks.
    features = np.dstack((rgb/255., dz/height))
    target = np.where(mask[..., None], features, 0)
    h, w = depth.shape
    count = valid.reshape(h//4, 4, w//4, 4).sum((1, 3))
    sums = target.reshape(h//4, 4, w//4, 4, 4).sum((1, 3))
    camera = dict(K=np.diag([.25, .25, 1]) @ top["K"],
                  world_T_camera=top["world_T_camera"])
    return (camera, torch.tensor(sums/count.clip(1)[..., None]),
            torch.tensor(count >= 8), plane, height)


def _loss(cloud, pose, view, tangent=None):
    import torch
    import m51_visual

    camera, target, valid, plane, height = view
    p = torch.tensor(pose, dtype=torch.float64, requires_grad=tangent is not None)
    rgb, depth, alpha = m51_visual.render(cloud, p, camera, valid.shape)
    relief = alpha*(plane-depth)/height
    pred = torch.cat((rgb, relief[..., None]), dim=-1)
    loss = (pred-target)[valid].square().mean()
    if not torch.isfinite(loss) or not (alpha[valid] > .05).any():
        raise ValueError("invalid projection")
    if tangent is None:
        return float(loss)
    grad, = torch.autograd.grad(loss, p)
    return float(loss.detach()), float(grad.numpy() @ tangent)


def fit(directory):
    """Fit the #71 sweep once. Persist the entire return value before evaluation."""
    from m51_scene import probe

    data, path, frames = _read(directory)
    saved = data["saved"]
    if data["actions"] != probe(saved) or "intervention" in data:
        raise ValueError("expected training sweep")

    import jax
    import torch
    import m51_visual

    torch.set_num_threads(1)
    if not jax.config.x64_enabled:
        raise ValueError("set JAX_ENABLE_X64=1")
    world = saved["world"]
    cloud = m51_visual.build(world, pitch=.012)
    belief = saved["belief"]
    mu = belief["values"][KEY]
    run = replay.mjx_replay(replay.model(saved), path)
    (q, hits), (dq, _) = jax.jvp(run, (mu,), (1.,))
    q, hits, dq = map(np.asarray, (q, hits, dq))
    if not np.isfinite(q).all() or not hits.any():
        raise ValueError("invalid replay or no contact")
    t = min((i for i in frames if hits.argmax() < i < len(q)), default=None)
    if t is None or t-hits.argmax() > 100:
        raise ValueError("missing early exposure")
    switches = np.flatnonzero(np.diff(hits, prepend=False))
    geometry = _geometry(saved, path)
    eps = 1e-5
    lo, hi = belief["bounds"][KEY]
    if not lo <= mu-eps < mu+eps <= hi:
        raise ValueError("central difference outside bounds")
    plus, minus = [np.asarray(run(v)[0]) for v in (mu+eps, mu-eps)]

    def check(i, view):
        loss, grad = _loss(cloud, q[i], view, dq[i])
        fd = (_loss(cloud, plus[i], view)-_loss(cloud, minus[i], view))/(2*eps)
        finite = bool(np.isfinite(grad) and np.isfinite(dq[:i+1]).all())
        stable = bool(finite and grad*fd > 0 and abs(fd) > 1e-10
                      and abs(grad-fd) <= .1*abs(fd))
        return dict(frame=i, loss=loss, grad=grad if finite else None, fd=fd,
                    stable=stable, decision="diagnostic_only" if stable else "reject")

    view = _view(world, frames[t])
    short = check(t, view)
    end = max(i for i in frames if i < len(q))
    if end <= t:
        raise ValueError("missing long exposure")
    try:
        long = check(end, _view(world, frames[end]))
    except ValueError as exc:
        long = dict(frame=end, stable=False, decision="reject", reason=str(exc))
    before = after = short["loss"]
    trials = []
    if short["stable"]:
        for step in (.05, .01, .001, .0001, eps):
            value = float(mu-np.sign(short["grad"])*step)
            try:
                candidate = _change(saved, value)
                loss = _loss(cloud, np.asarray(run(value)[0])[t], view)
            except ValueError as exc:
                trials.append(dict(mu=value, reject=str(exc)))
                continue
            trials.append(dict(mu=value, loss=loss, accepted=loss < before))
            if loss < before:
                saved, after = candidate, loss
                break
        short["decision"] = "accept" if after < before else "rollback"
    return dict(training_video=_video_id(frames), initial=mu, saved=saved, short=short, long=long, trials=trials,
                before=before, after=after, switches=switches.tolist(), geometry=geometry,
                max_gap_ms=max((b-a for a,b in path.gaps), default=0),
                fallback="initial" if after == before else "short_only")


def _change(saved, value):
    if "parameters" in saved:
        import m51_params
        return m51_params.update(saved, {KEY: value}, source="M5.1 RGB-D replay")
    return dict(saved, belief=m32.update(saved["belief"], {KEY: value}))


def _geometry(saved, path):
    full, a = replay.native(replay.model(saved, full=True), path)
    proxy, b = replay.native(replay.model(saved), path)
    dist = np.linalg.norm(full[:, :3]-proxy[:, :3], axis=1)
    dot = np.abs((full[:, 3:]*proxy[:, 3:]).sum(axis=1))
    return dict(rms_m=float(np.sqrt(np.mean(dist**2))), max_m=float(dist.max()),
                max_rad=float(2*np.arccos(dot.min().clip(0, 1))),
                full_contacts=int(a.sum()), proxy_contacts=int(b.sum()))


def evaluate(frozen, directory):
    """Compare two fixed snapshots on the shorter, separately captured push."""
    from m51_fit_capture import VERSION, intervention

    data, path, frames = _read(directory)
    if data.get("intervention") != VERSION or data["actions"] != intervention(data["saved"]):
        raise ValueError("expected independent development intervention")
    if frozen["training_video"] == _video_id(frames):
        raise ValueError("reused training video")
    import torch
    import m51_visual

    torch.set_num_threads(1)
    saved = frozen["saved"]
    world = saved["world"]
    cloud = m51_visual.build(world, pitch=.012)
    ticks = list(range(4200, 5401, 200))
    if any(t not in frames or t >= len(path.pose) for t in ticks):
        raise ValueError("incomplete development exposures")
    views = [_view(world, frames[t]) for t in ticks]

    def predict(snapshot):
        poses, hits = replay.native(replay.model(snapshot, full=True), path)
        scores, losses = [], []
        for t, view in zip(ticks, views):
            camera, target, valid, _, _ = view
            _, _, alpha = m51_visual.render(cloud, torch.tensor(poses[t]), camera, valid.shape)
            observed = (target[..., 3] >= .5) & valid
            predicted = (alpha >= .5) & valid
            if not observed.any():
                raise ValueError("no visible object")
            scores.append(float((observed & predicted).sum()/(observed | predicted).sum()))
            losses.append(_loss(cloud, poses[t], view))
        return dict(mu=snapshot["belief"]["values"][KEY], contacts=int(hits.sum()),
                    visible_iou=float(np.mean(scores)), iou_by_frame=scores,
                    loss=float(np.mean(losses)), loss_by_frame=losses,
                    final_xyz_m=poses[-1, :3].tolist())

    return dict(intervention=VERSION, frames=ticks,
                before=predict(_change(saved, frozen["initial"])), after=predict(saved),
                geometry=_geometry(saved, path))


if __name__ == "__main__":
    import argparse
    import resource
    import sys
    from m51_replay_check import limit_memory

    if sys.platform == "darwin":
        limit_memory()
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evaluate", type=Path, metavar="FROZEN")
    args = parser.parse_args()
    if args.evaluate:
        result = evaluate(json.loads(args.evaluate.read_text()), args.directory)
    else:
        result = fit(args.directory)
    result["peak_rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with args.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
    print({k:v for k,v in result.items() if k not in ("saved", "switches")})
