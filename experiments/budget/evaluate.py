"""Evaluate validation-selected and final budget checkpoints on the frozen MOVi-A panels."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from experiments.data.fetch import REV
from experiments.dynamics.evaluate import write_csv
from experiments.dynamics.model import LocalImpulseGNN
from experiments.scale import evaluate as heldout
from experiments.scale.validate_heldout import score as validation_score

HERE = Path(__file__).resolve().parent
SCALE = heldout.RESULTS
METHODS = ("historical", "w48_matched", "w96_matched", "w48_best", "w96_best", "w48_last", "w96_last")
METRICS = {
    "impulses": ("pair_vector_Ns", "pair_magnitude_Ns", "body_vector_Ns", "body_magnitude_Ns"),
    "rollouts": ("mean_position_m", "mean_rotation_rad", "mean_velocity_m_s", "mean_omega_rad_s",
                 "final_position_m", "final_rotation_rad", "final_velocity_m_s", "final_omega_rad_s"),
}
COMPARISONS = (("w48_best", "historical"), ("w96_best", "historical"),
               ("w96_best", "w48_best"), ("w96_last", "w48_last"),
               ("w96_matched", "w48_matched"), ("w48_last", "w48_matched"),
               ("w96_last", "w96_matched"), ("w48_best", "w48_matched"),
               ("w96_best", "w96_matched"))


def frozen_panels(root):
    extension = json.loads((SCALE / "extension/windows.json").read_text())
    primary = json.loads((SCALE / "evaluation/windows.json").read_text())
    scene, = (r for r in primary["scenes"] if r["scene"] == "movi_4")
    window, = (w for w in scene["windows"] if w["impact"] == 31 and w["ids"] == [0, 2])
    movi4 = dict(primary, scenes=[dict(scene, windows=[window])])
    with gzip.open(SCALE.parent / "manifest-full.json.gz", "rt") as f:
        pinned = json.load(f)
    manifest = json.loads((root / "manifest.json").read_text())
    if not all(m["revision"] == REV for m in (extension, primary, manifest, pinned)):
        raise ValueError("unexpected source revision")
    def validation_rows(records):
        return sorted((r for r in records if r["split"] == "validation" and 12 <= r["row"] < 120),
                      key=lambda r: r["row"])
    validation = validation_rows(manifest["scenes"])
    if validation != validation_rows(pinned["scenes"]) or len(validation) != 108:
        raise ValueError("validation rows differ from the frozen official cohort")
    for record in [*extension["scenes"], scene, *validation]:
        if heldout.sha(root / record["path"]) != record["sha256"]:
            raise ValueError(f"unverified trajectory: {record['scene']}")
    return {"extension": extension, "movi_4_frame31": movi4}, validation


def checkpoint_info(name, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    width = state["width"]
    expected_width = 96 if name.startswith("w96_") else 48
    if width != expected_width or state["revision"] != REV or not np.isclose(state["dt"], 1/240):
        raise ValueError(f"{name} checkpoint width, timestep or data revision differs")
    model = LocalImpulseGNN(width)
    model.load_state_dict(state["state_dict"])
    if name == "historical":
        run = json.loads((SCALE / "full/run.json").read_text())
        if heldout.sha(path) != run["sha256"]["best.pt"]:
            raise ValueError("historical best checksum differs")
        updates = state["updates"]
        row, = (r for r in heldout.read(SCALE / "full/curve.csv") if int(r["optimizer_updates"]) == updates)
        exposure = int(row["examples_seen"])
    else:
        updates, exposure = int(state["update"]), int(state["exposure"])
        cfg = json.loads((HERE / "config.json").read_text())
        if not (0 < exposure <= cfg["graph_presentations"] and exposure == updates * cfg["batch_size"]):
            raise ValueError(f"invalid update/exposure for {name}")
        if name.endswith("_last") and exposure != cfg["graph_presentations"]:
            raise ValueError(f"incomplete training budget for {name}")
        if name.endswith("_matched") and updates != cfg["matched_update"]:
            raise ValueError(f"incorrect early matched update for {name}")
    return dict(method=name, width=width, parameters=sum(p.numel() for p in model.parameters()),
                updates=updates, exposures=exposure, weights_sha256=heldout.sha(path))


def scene_metric(rows, key):
    groups = heldout.scene_scores(rows, key)
    scenes = sorted(groups)
    return scenes, np.asarray([groups[k] for k in scenes])


def summaries(out, names, provenance, panels, validation):
    estimates, contrasts = [], []
    def add(panel, kind, key, scores, n_windows, weights=None):
        # The published validation metric weights supervised bodies. Test panels weight scenes equally.
        n = len(next(iter(scores.values())))
        weights = np.ones(n) if weights is None else weights
        draws = np.random.default_rng(heldout.SEED).integers(n, size=(heldout.DRAWS, n))
        def measure(vector):
            mean = np.average(vector, weights=weights)
            if n == 1:
                return mean, "", ""
            sampled = np.sum(vector[draws] * weights[draws], axis=1) / weights[draws].sum(axis=1)
            lo, hi = np.quantile(sampled, [.025, .975])
            return mean, lo, hi
        base = dict(panel=panel, task=kind, metric=key, scenes=n, windows=n_windows)
        for method, vector in scores.items():
            mean, lo, hi = measure(vector)
            estimates.append(dict(**base, method=method, mean=mean, lo95=lo, hi95=hi))
        for method, ref in COMPARISONS:
            if method in scores and ref in scores:
                delta = scores[method] - scores[ref]
                mean, lo, hi = measure(delta)
                contrasts.append(dict(**base, method=method, reference=ref, delta=mean, lo95=lo,
                                      hi95=hi, wins=int((delta < 0).sum()), ties=int((delta == 0).sum())))

    def verify(path, method):
        rows = heldout.read(path)
        if not rows or any(r["weights_sha256"] != provenance[method]["weights_sha256"] for r in rows):
            raise ValueError(f"checkpoint mismatch in {path}")
        return rows

    for panel, protocol in panels.items():
        for kind, metrics in METRICS.items():
            expected = [(s["scene"], w["impact"], tuple(w["ids"]), w["first"], w["last"])
                        for s in protocol["scenes"] for w in s["windows"]
                        if kind == "impulses" or w.get("rollout", True)]
            by_method = {}
            for name in names:
                rows = verify(out / panel / f"{name}_{kind}.csv", name)
                ids = [(r["scene"], int(r["impact"]), tuple(map(int, r["ids"].split(","))),
                        int(r["first"]), int(r["last"])) for r in rows]
                if ids != expected or any(r["method"] != name for r in rows):
                    raise ValueError(f"{panel} {name} rows differ from the frozen {kind} windows")
                by_method[name] = rows
            for key in metrics:
                scores = {m: scene_metric(rows, key)[1] for m, rows in by_method.items()}
                task = "instantaneous_gt_state" if kind == "impulses" else "autonomous_48_steps"
                add(panel, task, key, scores, len(expected))

    body_counts = graph_counts = None
    scores = {}
    scenes = sorted(r["scene"] for r in validation)
    for name in names:
        rows = verify(out / "validation108" / f"{name}.csv", name)
        selected = sorted((r for r in rows if r["scene"] != "all108"), key=lambda r: r["scene"])
        if [r["scene"] for r in selected] != scenes or any(r["checkpoint"] != name for r in rows):
            raise ValueError(f"incorrect validation cohort for {name}")
        counts = np.asarray([int(r["active_bodies"]) for r in selected])
        graphs = np.asarray([int(r["graphs"]) for r in selected])
        if body_counts is not None and (not np.array_equal(counts, body_counts)
                                        or not np.array_equal(graphs, graph_counts)):
            raise ValueError("unequal validation graph or supervision counts")
        body_counts, graph_counts = counts, graphs
        scores[name] = np.asarray([float(r["one_step_loss"]) for r in selected])
        aggregate, = (r for r in rows if r["scene"] == "all108")
        np.testing.assert_allclose(np.average(scores[name], weights=counts), float(aggregate["one_step_loss"]))
    add("validation108", "instantaneous_gt_state", "one_step_loss", scores, int(graph_counts.sum()), body_counts)
    write_csv(out / "estimates.csv", estimates)
    if contrasts:
        write_csv(out / "paired.csv", contrasts)
    elif (out / "paired.csv").exists():
        (out / "paired.csv").unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("checkpoint_root", type=Path, help="contains w48/ and w96/ subdirectories")
    parser.add_argument("--out", type=Path, default=HERE / "results/evaluation")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    panels, validation = frozen_panels(args.data_root)
    paths = {}
    for name in args.methods:
        if name == "historical":
            paths[name] = SCALE / "full/best.pt"
        else:
            width, choice = name.split("_")
            paths[name] = args.checkpoint_root / width / f"{choice}.pt"
    info = {name: checkpoint_info(name, path) for name, path in paths.items()}
    if "w48_last" in info and "w96_last" in info and any(
            info["w48_last"][k] != info["w96_last"][k] for k in ("updates", "exposures")):
        raise ValueError("final width comparison requires matched update and exposure counts")
    if not args.summarize_only:
        for panel, protocol in panels.items():
            dest = args.out / panel
            dest.mkdir(exist_ok=True)
            for name, path in paths.items():
                heldout.evaluate(args.data_root, dest, protocol, name, path)
        dest = args.out / "validation108"
        dest.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory() as work:
            combined = Path(work) / "scores.csv"
            validation_score(args.data_root, paths, combined)
            rows = heldout.read(combined)
            for name in paths:
                subset = [dict(r, weights_sha256=info[name]["weights_sha256"]) for r in rows if r["checkpoint"] == name]
                write_csv(dest / f"{name}.csv", subset)
    summaries(args.out, args.methods, info, panels, validation)
    write_csv(args.out / "checkpoints.csv", list(info.values()))


if __name__ == "__main__":
    main()
