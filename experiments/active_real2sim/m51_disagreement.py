"""Command-only top depth previews for an M5.1 ensemble."""
import numpy as np


def compare(a, b, *, noise_m, residual_m, cost_s):
    """Compare relief stacks in metres. NaN denotes unknown, zero denotes table."""
    if (not np.isfinite([noise_m, residual_m, cost_s]).all()
            or noise_m <= 0 or residual_m < 0 or cost_s <= 0 or a.shape != b.shape):
        raise ValueError("invalid scales or unmatched videos")
    support = (a > 0) | (b > 0)
    mask = support & np.isfinite(a) & np.isfinite(b)
    count = int(mask.sum())
    coverage = count / max(1, int(support.sum()))
    rms = float(np.sqrt(np.mean((a[mask]-b[mask])**2))) if count else None
    scale = float(np.hypot(noise_m, residual_m))
    return dict(visible=count, coverage=coverage, rms_m=rms, scale_m=scale,
                score=coverage * max(0., (rms or 0.)/scale - 1) / cost_s)


def relief(depth, plane, height):
    dz = plane - depth.astype(float)
    valid = (depth > 0) & (dz >= -.012) & (dz <= height+.012)
    return np.where(valid, np.where(dz > .012, dz, 0.), np.nan)


def _groups(saved):
    w = saved["world"]
    local = saved.get("attributes", {})
    return dict(geometry=(w["boxes_m"], w.get("display_m"), local.get("y_scale")),
                registration=(w["origin_m"], w.get("joint_rad"), w.get("table")),
                physics=(saved["belief"]["values"], local.get("table_mu")))


def rank(members, videos, history_m, *, cost_s, noise_m=.001):
    """Strongest testable contrast, without treating member counts as probabilities."""
    from itertools import combinations

    if any(not np.isfinite(history_m[i]) or history_m[i] < 0 for i in members):
        raise ValueError("expected finite nonnegative historical RMS errors")
    pairs = []
    for i, j in combinations(sorted(members), 2):
        a, b = _groups(members[i]), _groups(members[j])
        residual = max(history_m[i], history_m[j])
        metrics = compare(videos[i], videos[j], noise_m=noise_m,
                          residual_m=residual, cost_s=cost_s)
        pairs.append(dict(ids=[i, j], changes=[k for k in a if a[k] != b[k]],
                          residual_m=residual, **metrics))
    pairs.sort(key=lambda row: -row["score"])
    return dict(score=pairs[0]["score"] if pairs else 0., pairs=pairs,
                cost_s=cost_s, noise_m=noise_m)


def _image(top, world):
    from target_client import decode_camera

    plane = top["world_T_camera"][2][3] - world["origin_m"][2]
    height = max(box[5] for box in world.get("display_m", world["boxes_m"]))
    return relief(decode_camera(top)[1], plane, height)


def _preview(saved, actions, panda, frames):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from m4_world import World
    from m51_attributes import export_snapshot

    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"world"
        export_snapshot(saved, panda, path)
        world = World(path)
        try:
            servo = world.system0
            images = []
            for action in actions:
                servo.submit(action)
                while servo.pending:
                    servo.tick(lambda *_: None)
                    if servo.frame in frames:
                        images.append(_image(world.observe()["top"], saved["world"]))
            if len(images) != len(frames) or any(w.number for w in world.data.warning):
                raise ValueError("incomplete or unstable preview")
            return np.stack(images)
        finally:
            world.close()


def candidate(members, actions, panda, frames, history_m, *, noise_m=.001):
    """Run sequential System 0 packets from reset. Return JSON metrics and relief stacks."""
    frames = list(frames)
    if not frames or sorted(set(frames)) != frames or any(t <= 0 or t % 100 for t in frames):
        raise ValueError("expected increasing 10 Hz exposures")
    cost = actions[-1]["points"][-1]["frame"]/1000
    videos = {i: _preview(saved, actions, panda, frames) for i, saved in members.items()}
    result = rank(members, videos, history_m, cost_s=cost, noise_m=noise_m)
    return dict(result, frames=frames), videos


def errors(videos, observed):
    """Measure all members on exactly the same visible pixels of a development video."""
    stack = np.stack([observed, *videos.values()])
    mask = np.isfinite(stack).all(axis=0) & (stack > 0).any(axis=0)
    if not mask.any():
        raise ValueError("no common visible evidence")
    return {i: float(np.sqrt(np.mean((v[mask]-observed[mask])**2)))
            for i, v in videos.items()}


def check(state, radar, short, panda):
    """Fixed #72 development contrast. Never drive previews with measured motion."""
    if len(state["history"]) != 1:
        raise ValueError("expected #75 v1 only")
    import json
    from pathlib import Path

    from m51_fit import _video_id
    from m51_fit_capture import intervention
    from m51_scene import probe

    members = state["members"]
    saved = members[state["best"]]
    frames = list(range(4200, 5401, 200))

    def observe(root, actions):
        data = json.loads((Path(root)/"public.json").read_text())
        if data["actions"] != actions or data["saved"]["world"] != saved["world"]:
            raise ValueError("different initial estimate or commands")
        rows = json.loads((Path(root)/"top.json").read_text())
        video = {round(r["top"]["time_s"]*1000): r["top"] for r in rows}
        if len(video) != len(rows) or not set(frames).issubset(video):
            raise ValueError("invalid exposure sequence")
        return _video_id(video), np.stack([_image(video[t], saved["world"]) for t in frames])

    long_actions = probe(saved)
    source, old = observe(radar, long_actions)
    if state["history"] != [source]:
        raise ValueError("wrong history")
    _, baseline = candidate(members, long_actions, panda, frames, dict.fromkeys(members, 0.))
    history = errors(baseline, old)
    actions = intervention(saved)
    forecast, videos = candidate(members, actions, panda, frames, history)
    print(json.dumps(dict(history_m=history, forecast=forecast)), flush=True)
    digest, new = observe(short, actions)
    if digest == source:
        raise ValueError("duplicate observation")
    return dict(video=digest, dev_m=errors(videos, new))


if __name__ == "__main__":
    import json
    import os
    import sys
    from pathlib import Path

    state_file, radar_dir, short_dir = sys.argv[1:]
    print(json.dumps(check(json.loads(Path(state_file).read_text()), radar_dir, short_dir,
                           os.environ["M4_PANDA"])))
