"""Paired one-dimensional searches on #72's fixed short exposure."""
import math
import random
import time


def search(method, seed, initial, bounds, score, *, equal=False):
    if method not in ("free", "grad", "hybrid"):
        raise ValueError(method)
    rng = random.Random(seed)
    trace = []
    calls = dict(forward=0, jvp=0)
    lo, hi = bounds

    def measure(x, role, grad=False):
        start = time.perf_counter()
        kind = "jvp" if grad else "forward"
        calls[kind] += 1
        error = None
        try:
            loss, slope = score(x, grad)
            if not math.isfinite(loss):
                raise ValueError("nonfinite loss")
            if slope is not None and not math.isfinite(slope):
                slope = None
        except ValueError as exc:
            if role == "initial":
                raise
            loss = slope = None
            error = str(exc)
        trace.append(dict(mu=x, role=role, kind=kind, error=error, loss=loss, slope=slope,
                          seconds=time.perf_counter()-start))
        return loss, slope

    guided = method != "free"
    eps = 1e-5
    if not lo <= initial <= hi or ((guided or equal) and
                                   not lo <= initial-eps < initial+eps <= hi):
        raise ValueError("initial or diagnostic outside domain")
    best, slope = measure(initial, "initial", guided or equal)
    mu = initial
    stop = "budget"
    fd = stable = None
    if guided or equal:
        plus, minus = [measure(initial+d, "diagnostic")[0] for d in (eps, -eps)]
        if None not in (plus, minus):
            fd = (plus-minus)/(2*eps)
        stable = (fd is not None and slope is not None and slope*fd > 0
                  and abs(fd) > 1e-10 and abs(slope-fd) <= .1*abs(fd))
    for i, step in enumerate((.05, .01, .001, .0001)):
        if method == "grad" and not stable:
            stop = "unstable gradient"
            break
        use_grad = stable and guided and (method == "grad" or i < 2)
        if use_grad:
            x = initial-math.copysign(step, slope)
        else:
            x = mu+rng.uniform(-step, step)
        x = min(hi, max(lo, x))
        loss, _ = measure(x, "gradient" if use_grad else "random")
        accepted = loss is not None and loss < best
        if accepted:
            mu, best = x, loss
        trace[-1].update(accepted=accepted, best=best)
    return dict(method=method, seed=seed, equal=equal, mu=mu, loss=best,
                stop=stop, fd=fd, stable=stable, calls=calls, trace=trace)


def compare(directory):
    import jax
    import numpy as np
    import torch

    import m51_fit as fit
    import m51_visual
    from m51_scene import probe

    torch.set_num_threads(1)
    data, path, frames = fit._read(directory)
    saved = data["saved"]
    if not jax.config.x64_enabled or "intervention" in data or data["actions"] != probe(saved):
        raise ValueError("expected x64 and training sweep")
    initial = saved["belief"]["values"][fit.KEY]
    bounds = saved["belief"]["bounds"][fit.KEY]
    world = saved["world"]
    cloud = m51_visual.build(world, pitch=.012)
    run = fit.replay.mjx_replay(fit.replay.model(saved), path)
    start = time.perf_counter()
    poses, hits = run(initial)
    contact = np.flatnonzero(hits)
    if not len(contact):
        raise ValueError("no initial contact")
    frame = min(t for t in frames if contact[0] < t < len(poses))
    if frame-contact[0] > 100:
        raise ValueError("missing early exposure")
    view = fit._view(world, frames[frame])
    warmup = time.perf_counter()-start

    def score(x, grad):
        fit._change(saved, x)
        if grad:
            (q, _), (dq, _) = jax.jvp(run, (x,), (1.,))
            q, dq = np.asarray(q), np.asarray(dq)
            if not np.isfinite(q).all():
                raise ValueError("invalid replay")
            loss, slope = fit._loss(cloud, q[frame], view, dq[frame])
            return loss, slope if np.isfinite(dq[:frame+1]).all() else None
        return fit._loss(cloud, np.asarray(run(x)[0])[frame], view), None

    runs = []
    for equal in (False, True):
        for seed in (42, 91):
            for method in ("free", "grad", "hybrid"):
                start = time.perf_counter()
                result = search(method, seed, initial, bounds, score, equal=equal)
                result["seconds"] = time.perf_counter()-start
                runs.append(result)
                print(method, seed, equal, result["mu"], result["loss"], result["seconds"], flush=True)
    return dict(training_video=fit._video_id(frames), initial=initial, bounds=bounds,
                saved=saved, frame=frame, steps=len(path.velocity), runs=runs,
                shared_forward_seconds=warmup)


def evaluate(frozen, directory):
    import m51_fit as fit

    results = []
    for run in frozen["runs"]:
        start = time.perf_counter()
        snapshot = fit._change(frozen["saved"], run["mu"])
        result = fit.evaluate(dict(saved=snapshot, initial=frozen["initial"],
                                   training_video=frozen["training_video"]), directory)
        result.update(seconds=time.perf_counter()-start,
                      **{k: run[k] for k in ("method", "seed", "equal")})
        results.append(result)
    return dict(results=results)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    import resource
    import sys

    start = time.perf_counter()
    if sys.platform == "darwin":
        from m51_replay_check import limit_memory
        limit_memory()
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evaluate", type=Path)
    args = parser.parse_args()
    if args.evaluate:
        report = evaluate(json.loads(args.evaluate.read_text()), args.directory)
    else:
        report = compare(args.directory)
    report.update(seconds=time.perf_counter()-start,
                  peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
