"""Fixed official-test evaluation of MOVi-A contact response and autonomous motion."""
import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.data.fetch import REV
from experiments.dynamics.evaluate import write_csv
from experiments.dynamics.metrics import MeshMeasurements, state_errors
from experiments.dynamics.model import CHECKPOINT, load_response
from experiments.dynamics.physics import analytical, graph, step
from experiments.dynamics.scene import load_scene

RESULTS = Path(__file__).resolve().parent / "results"
WEIGHTS = {
    "analytical": None,
    "released": CHECKPOINT,
    "six_72": RESULTS / "six/epoch072.pt",
    "expanded_u1170": RESULTS / "expanded/update001170.pt",
    "expanded_u4680": RESULTS / "expanded/update004680.pt",
    "six_best": RESULTS / "six/best.pt",
    "expanded_72": RESULTS / "expanded/epoch072.pt",
    "expanded_18": RESULTS / "expanded/epoch018.pt",
    "expanded_best": RESULTS / "expanded/best.pt",
}
EXTENSION_WEIGHTS = {k: WEIGHTS[k] for k in ("analytical", "released", "expanded_best")}
EXTENSION_WEIGHTS["full_best"] = RESULTS / "full/best.pt"
EXTENSION_WEIGHTS["zero"] = None
PRIMARY_COMPARISONS = {
    "expanded_best": ("analytical", "released", "six_best", "expanded_18"),
    "expanded_18": ("released",),
    "six_best": ("released",),
    "expanded_u1170": ("released",),
    "expanded_u4680": ("six_72",),
    "expanded_72": ("six_72", "expanded_18", "expanded_best"),
}
EXTENSION_COMPARISONS = {"full_best": ("analytical", "released", "expanded_best", "zero"),
                         "expanded_best": ("analytical", "released")}
SEED = 20261209
PREVIOUS = {"movi_4", "movi_72"}
DRAWS = 10000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(root, manifest_name, extension=False):
    manifest = json.loads((root / manifest_name).read_text())
    if manifest["revision"] != REV:
        raise ValueError(f"Expected pinned source revision {REV}")
    records = sorted((r for r in manifest["scenes"] if r["split"] == "test"),
                     key=lambda r: r["row"])
    rows = range(16, 120) if extension else range(16)
    records = [r for r in records if r["row"] in rows]
    if [r["row"] for r in records] != list(rows):
        raise ValueError(f"Expected contiguous official test rows {rows.start} through {rows.stop - 1}")
    result = []
    for r in records:
        path = root / r["path"]
        if sha(path) != r["sha256"]:
            raise ValueError(f"Test trajectory checksum mismatch for {path}")
        with np.load(path, allow_pickle=False) as data:
            steps, n = data["positions"].shape[:2]
        windows = [] if extension else [dict(phase="prefix", first=0, last=48, ids=list(range(n)), impact=None)]
        for idx, event in enumerate(sorted(r["events"], key=lambda e: (e["frame"], e["pair"]))):
            t = event["frame"]
            first = max(0, min(t - 8, steps - 49))
            windows.append(dict(phase="impact", first=first, last=first + 48,
                                ids=sorted(event["pair"]), impact=t))
            if extension:
                windows[-1]["rollout"] = idx == 0
        for w in ([] if extension else r["windows"]):
            windows.append(dict(phase=w["phase"], first=w["start"], last=w["end"],
                                ids=w["bodies"], impact=None))
        result.append(dict(scene=r["scene"], row=r["row"], path=r["path"], sha256=r["sha256"], windows=windows))
    return dict(revision=manifest["revision"], count=128, bootstrap_seed=SEED,
                bootstrap_draws=DRAWS, previous=sorted(PREVIOUS),
                units={"impulse": "N s", "position": "m", "rotation": "rad",
                       "velocity": "m/s", "omega": "rad/s"},
                impact_target="Inferred gravity-corrected net impulse on bodies from consecutive trajectory velocities",
                pair_convention="Signed sum of pair-edge impulses on higher numbered body",
                rollout="Start once from observed first frame, update all bodies; body/time means exclude initial frame",
                uncertainty="Equal scene weight after averaging its windows; paired percentile bootstrap resamples scenes",
                scenes=result)


def impulse(scene, t, ids, response):
    s = scene.state(t)
    g = graph(scene.bodies, s, scene.margin, scene.gravity)
    a, b = ids
    owners_i, owners_j = g.owner[g.i], g.owner[g.j]
    mask = (owners_i == a) & (owners_j == b)
    # Solver stores the impulse acting positively on the j endpoint.
    edge = response(scene.bodies, s, g, scene.dt)
    pair_j = edge[mask].sum(axis=0)
    dv = scene.state(t + 1).velocity[ids] - s.velocity[ids] - scene.gravity * scene.dt
    target = np.asarray([scene.bodies[i].mass for i in ids])[:, None] * dv
    pred = np.array([edge[owners_j == i].sum(axis=0) - edge[owners_i == i].sum(axis=0)
                     for i in ids])
    norm = np.linalg.norm
    return dict(edges=int(mask.sum()), gt_j_Ns=norm(target[1]), pred_pair_j_Ns=norm(pair_j),
                pair_vector_Ns=norm(pair_j - target[1]),
                pair_magnitude_Ns=abs(norm(pair_j) - norm(target[1])),
                body_vector_Ns=norm(pred - target, axis=1).mean(),
                body_magnitude_Ns=abs(norm(pred, axis=1) - norm(target, axis=1)).mean(),
                **{f"{label}_{axis}_Ns": x for label, vec in (("gt_j", target[1]),
                   ("pred_pair_j", pair_j)) for axis, x in zip("xyz", vec)})


def rollout_metrics(scene, meshes, window, response):
    ids = window["ids"]
    state = initial = scene.state(window["first"])
    values = defaultdict(list)
    table_depth, pair_depth, drift = 0., 0., 0.
    at_event = dict(rollout_edges_at_event="", rollout_pair_Ns_at_event="")
    def event_response(bodies, current, g, dt):
        edge = response(bodies, current, g, dt)
        mask = (g.owner[g.i] == ids[0]) & (g.owner[g.j] == ids[1])
        at_event.update(rollout_edges_at_event=int(mask.sum()),
                        rollout_pair_Ns_at_event=np.linalg.norm(edge[mask].sum(axis=0)))
        return edge
    for frame in range(window["first"] + 1, window["last"] + 1):
        callback = event_response if frame - 1 == window["impact"] else response
        state = step(scene.bodies, state, scene.dt, callback, scene.gravity, scene.margin)
        for key, errors in state_errors(state, scene.state(frame), ids).items():
            values[key].append(float(errors.mean()))
        if window["phase"] != "prefix":
            table, pair = meshes.penetration(state, ids)
            table_depth, pair_depth = max(table_depth, table), max(pair_depth, pair)
        drift = max(drift, np.linalg.norm(state.position[ids] - initial.position[ids], axis=1).max())
    metrics = {f"{tag}_{k}": fn(v) for k, v in values.items()
               for tag, fn in (("mean", np.mean), ("final", lambda x: x[-1]))}
    return dict(**metrics, **at_event, max_table_m=table_depth if window["phase"] != "prefix" else "",
                max_pair_depth_m=pair_depth if window["phase"] != "prefix" else "",
                max_displacement_m=drift)


def zero_response(bodies, state, graph, dt):
    return np.zeros_like(graph.point)


def evaluate(root, out, protocol, method, path):
    weights_sha = sha(path) if path else method
    response = load_response(path) if path else {"analytical": analytical, "zero": zero_response}[method]
    rolls, impacts = [], []
    for r in protocol["scenes"]:
        scene = load_scene(root / r["path"], count=protocol["count"])
        meshes = MeshMeasurements(root / r["path"])
        for w in r["windows"]:
            identity = dict(scene=r["scene"], row=r["row"], phase=w["phase"], first=w["first"],
                            last=w["last"], impact=w["impact"], ids=",".join(map(str, w["ids"])),
                            method=method, weights_sha256=weights_sha)
            if w.get("rollout", True):
                rolls.append(dict(**identity, **rollout_metrics(scene, meshes, w, response)))
            if w["impact"] is not None:
                impacts.append(dict(**identity, **impulse(scene, w["impact"], w["ids"], response)))
    write_csv(out / f"{method}_rollouts.csv", rolls)
    write_csv(out / f"{method}_impulses.csv", impacts)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def scene_scores(rows, metric):
    groups = defaultdict(list)
    for r in rows:
        groups[r["scene"]].append(float(r[metric]))
    return {scene: np.mean(values) for scene, values in groups.items()}


def summarize(out, weights, comparisons, extension):
    estimates, contrasts = [], []
    tables = {"impulses": {}, "rollouts": {}}
    for method, path in weights.items():
        expected = sha(path) if path else method
        for kind, by_method in tables.items():
            csv_file = out / f"{method}_{kind}.csv"
            rows = read(csv_file)
            if not rows or any(r["method"] != method or r["weights_sha256"] != expected for r in rows):
                raise ValueError(f"{csv_file} does not match the requested method and checkpoint SHA-256")
            by_method[method] = rows
    events = tables["impulses"]["analytical"]
    covered = {(r["scene"], r["impact"], r["ids"]) for r in events if int(r["edges"]) > 0}
    def observed(r):
        return (r["scene"], r["impact"], r["ids"]) in covered
    cohorts = {"all": lambda r: True, "fresh": lambda r: r["scene"] not in PREVIOUS,
               "movi_4": lambda r: r["scene"] == "movi_4",
               "movi_4_frame31": lambda r: r["scene"] == "movi_4" and r["impact"] == "31" and r["ids"] == "0,2",
               "covered": lambda r: r["phase"] == "impact" and observed(r),
               "missed": lambda r: r["phase"] == "impact" and not observed(r)}
    if extension:
        cohorts = {k: cohorts[k] for k in ("all", "covered", "missed")}
    protocol = json.loads((out / "windows.json").read_text())
    coverage = []
    for r in protocol["scenes"]:
        hits = [e for e in events if e["scene"] == r["scene"]]
        coverage.append(dict(scene=r["scene"], row=r["row"], fresh=r["scene"] not in PREVIOUS,
                             events=len(hits), covered=sum(observed(e) for e in hits),
                             missed=sum(not observed(e) for e in hits)))
    write_csv(out / "coverage.csv", coverage)
    for kind, methods in tables.items():
        def identity(r):
            return tuple(r[k] for k in ("scene", "row", "phase", "first", "last", "impact", "ids"))
        expected = [identity(r) for r in methods["analytical"]]
        for name, rows in methods.items():
            if [identity(r) for r in rows] != expected:
                raise ValueError(f"{name} has a different test set")
        for cohort, keep in cohorts.items():
            for phase in sorted({r["phase"] for r in methods["analytical"]}):
                clips = {m: [r for r in rows if keep(r) and r["phase"] == phase]
                         for m, rows in methods.items()}
                if not clips["analytical"]:
                    continue
                metrics = ["pair_vector_Ns", "pair_magnitude_Ns", "body_vector_Ns", "body_magnitude_Ns"]
                if kind == "rollouts":
                    metrics = [k for k in clips["analytical"][0]
                               if k.startswith(("mean_", "final_", "max_")) and clips["analytical"][0][k] != ""]
                for metric in metrics:
                    by_method = {m: scene_scores(rows, metric) for m, rows in clips.items()}
                    scenes = sorted(by_method["analytical"])
                    draws = np.random.default_rng(SEED).integers(len(scenes), size=(DRAWS, len(scenes)))
                    key = dict(cohort=cohort, phase=phase, metric=metric, scenes=len(scenes),
                               windows=len(clips["analytical"]))
                    def bounds(x):
                        if len(x) < 2:
                            return "", ""
                        return np.quantile(x[draws].mean(axis=1), [.025, .975])
                    vectors = {m: np.array([scores[s] for s in scenes]) for m, scores in by_method.items()}
                    for m, x in vectors.items():
                        lo, hi = bounds(x)
                        estimates.append(dict(**key, method=m, mean=x.mean(), lo95=lo, hi95=hi))
                    for target, refs in comparisons.items():
                        for ref in refs:
                            delta = vectors[target] - vectors[ref]
                            lo, hi = bounds(delta)
                            contrasts.append(dict(**key, method=target, reference=ref, delta=delta.mean(),
                                                  lo95=lo, hi95=hi, wins=int((delta < 0).sum()),
                                                  ties=int((delta == 0).sum())))
    write_csv(out / "estimates.csv", estimates)
    write_csv(out / "paired.csv", contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--manifest-name", default="manifest.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--include-full", action="store_true", help="include full-cohort model on the original 16 scenes")
    parser.add_argument("--extension", action="store_true", help="evaluate official rows 16–119")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="METHOD=PATH",
                        help="override a named learned response checkpoint")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    weights = (EXTENSION_WEIGHTS if args.extension else WEIGHTS).copy()
    comparisons = dict(EXTENSION_COMPARISONS if args.extension else PRIMARY_COMPARISONS)
    if args.extension and not args.prepare_only:
        metadata = RESULTS / "full/samples.json"
        if metadata.exists():
            updates = int(json.loads(metadata.read_text())["expanded_best_update"])
            matched = f"full_u{updates}"
            weights[matched] = RESULTS / f"full/update{updates:06d}.pt"
            comparisons[matched] = ("expanded_best",)
        elif not args.methods or args.summarize_only or any(m.startswith("full_u") for m in args.methods):
            parser.error("matched-budget scoring requires full/samples.json from fit_full")
    if args.include_full and not args.extension:
        weights["full_best"] = EXTENSION_WEIGHTS["full_best"]
        comparisons["full_best"] = ("analytical", "released", "expanded_best")
    for arg in args.checkpoint:
        method, sep, path = arg.partition("=")
        if not sep or method not in weights or weights[method] is None or not path:
            parser.error("--checkpoint expects a known learned METHOD=PATH")
        weights[method] = Path(path)
    methods = args.methods or list(weights)
    if set(methods) - weights.keys():
        parser.error(f"supported methods are {', '.join(weights)}")
    if args.out is None:
        args.out = RESULTS / ("extension" if args.extension else "evaluation")
    args.out.mkdir(exist_ok=True, parents=True)
    protocol = freeze(args.data, args.manifest_name, args.extension)
    file = args.out / "windows.json"
    frozen = json.dumps(protocol, indent=2) + "\n"
    if not file.exists():
        # Multiple methods may start simultaneously. Publish only a complete protocol.
        with tempfile.NamedTemporaryFile(dir=args.out, mode="w") as tmp:
            tmp.write(frozen)
            tmp.flush()
            try:
                os.link(tmp.name, file)
            except FileExistsError:
                pass
    if file.read_text() != frozen:
        raise ValueError("Existing frozen windows differ from manifest")
    if args.prepare_only:
        return
    torch.set_num_threads(1)
    if not args.summarize_only:
        for method in methods:
            evaluate(args.data, args.out, protocol, method, weights[method])
    if args.summarize_only or set(methods) == set(weights):
        summarize(args.out, weights, comparisons, args.extension)


if __name__ == "__main__":
    main()
