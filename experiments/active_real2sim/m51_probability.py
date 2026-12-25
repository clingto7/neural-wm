"""M5.1 reset-wise generalized Bayes diagnostic for public encoder replay."""
import numpy as np


def observe(prior, predictions, observed):
    x = np.asarray(predictions, dtype=float)
    weights = np.asarray(prior, dtype=float)
    observed = np.asarray(observed, dtype=float)
    if (x.ndim != 2 or not x.size or observed.shape != (x.shape[1],)
            or weights.shape != (len(x),) or not np.all(weights > 0)
            or not np.isclose(weights.sum(), 1) or not np.isfinite(x).all()
            or not np.isfinite(observed).all()):
        raise ValueError("expected positive normalized weights and complete reset")
    bounds = []
    for column in x.T:
        order = column.argsort()
        indices = np.searchsorted(weights[order].cumsum(), [.1, .9])
        bounds.append(column[order[indices]].tolist())

    mse = np.mean((x - observed)**2, axis=1)
    mass = weights * np.exp(-(mse - mse.min()) / 8)
    mass /= mass.sum()
    ess = float(1 / (mass @ mass))
    collapsed = ess < len(weights) / 1.5
    if collapsed:
        mass = .9 * mass + .1 / len(weights)

    def report(intervals):
        low, high = np.asarray(intervals).T
        hits = (low <= observed) & (observed <= high)
        return dict(bounds=intervals, coverage=float(hits.mean()),
                    width_px=float((high - low).mean()), hits=hits.tolist())

    envelope = np.stack([x.min(axis=0), x.max(axis=0)], axis=1)
    return dict(weighted=report(bounds), ensemble=report(envelope.tolist()),
                posterior=mass.tolist(), ess=ess, collapsed=collapsed)


def _column(image):
    mass = image.sum(dim=0)
    if not 0 < float(mass.sum()) < np.inf:
        raise ValueError("empty or invalid projection")
    return float(np.average(4 * np.arange(len(mass)) + 2, weights=mass.numpy()))


def run(radar, short):
    """Freeze each reset's weights before opening the next public video."""
    import torch

    import m51_ensemble
    import m51_fit as fit
    import m51_fit_capture as capture
    import m51_replay as replay
    import m51_scene
    import m51_visual

    torch.set_num_threads(1)
    ticks = list(range(4200, 5401, 200))
    results = []
    for directory in (radar, short):
        data, motion, frames = fit._read(directory)
        video = fit._video_id(frames)
        if not results:
            saved = data["saved"]
            if "intervention" in data or data["actions"] != m51_scene.probe(saved):
                raise ValueError("expected development sweep")
            members = m51_ensemble.initialize(saved)["members"]
            prior = [1 / len(members)] * len(members)
            cloud = m51_visual.build(saved["world"], pitch=.012)
        elif (data["saved"] != saved or video == results[0]["video"]
              or data.get("intervention") != capture.VERSION
              or data["actions"] != capture.intervention(saved)):
            raise ValueError("expected distinct short reset of same world")
        if len(motion.pose) <= ticks[-1] or not set(ticks).issubset(frames):
            raise ValueError("missing development frames")

        views = [fit._view(saved["world"], frames[t]) for t in ticks]
        predictions = {}
        for name, member in members.items():
            poses, _ = replay.native(replay.model(member, full=True), motion)
            columns = []
            for t, (camera, _, valid, _, _) in zip(ticks, views, strict=True):
                pose = torch.tensor(poses[t], dtype=torch.float64)
                _, _, alpha = m51_visual.render(cloud, pose, camera, valid.shape)
                columns.append(_column(alpha))
            predictions[name] = columns
        observed = [_column(target[..., 3]) for _, target, *_ in views]
        result = observe(prior, list(predictions.values()), observed)
        results.append(dict(result, video=video, frames=ticks, prior=prior,
                            ids=list(members), predictions_px=predictions,
                            observed_px=observed))
        prior = result["posterior"]
    return results


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("radar")
    parser.add_argument("short")
    parser.add_argument("output")
    args = parser.parse_args()
    sequence = run(args.radar, args.short)
    with open(args.output, "x") as stream:
        json.dump(sequence, stream, indent=2, allow_nan=False)
        stream.write("\n")
