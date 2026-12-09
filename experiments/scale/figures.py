"""Render learning curves and the fixed movi_4 replay after a scale experiment."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.dynamics.evaluate import trace
from experiments.dynamics.metrics import MeshMeasurements
from experiments.dynamics.model import load_response
from experiments.dynamics.scene import DATA, load_scene

RESULTS = Path(__file__).resolve().parent / "results"


def curves():
    fig, grid = plt.subplots(2, 2, figsize=(10.5, 6.8), constrained_layout=True)
    colors = {"six": "#256985", "expanded": "#ac5631", "full": "#29816b"}
    common = grid[1, 1]
    for ax, (run, color) in zip(grid.flat, colors.items()):
        with (RESULTS / run / "curve.csv").open() as source:
            rows = list(csv.DictReader(source))
        epochs = [float(row.get("epoch_equivalent", row["epoch"])) for row in rows]
        updates = [int(row["optimizer_updates"]) for row in rows]
        validation = [float(row["validation_loss"]) for row in rows]
        train = [float(row["train_loss"]) for row in rows]
        best = int(np.argmin(validation))
        label = f"{len(json.loads((RESULTS / run / 'samples.json').read_text())['train'])} training scenes"
        ax.plot(epochs, train, color=color, ls="--", label="Training (online)")
        ax.plot(epochs, validation, color=color, label="Validation (fixed 2)")
        if run == "six":
            with (RESULTS / "seed-control/curves.csv").open() as source:
                repeats = list(csv.DictReader(source))
            vals = [[float(r["validation_loss"]) for r in repeats if int(r["epoch"]) == e]
                    for e in epochs]
            ax.fill_between(epochs, np.min(vals, axis=1), np.max(vals, axis=1),
                            color=color, alpha=.12, label="Validation range (3 seeds)")
        if run == "full":
            ax.plot(epochs, [float(row["additional10_loss"]) for row in rows],
                    color="#666666", lw=1.1, ls=":", label="Additional 10 (diagnostic)")
        ax.scatter(epochs[best], validation[best], marker="D", s=32, color=color, zorder=5)
        ax.set(title=label, xlabel="Passes over training graphs", ylabel="One-step loss")
        common.plot(updates, validation, color=color, label=label)
        common.scatter(updates[best], validation[best], marker="D", s=32, color=color)
    common.set(xlabel="Optimizer updates (log scale)", ylabel="Fixed validation loss",
               xscale="log", title="Same validation set at each budget")
    for ax in grid.flat:
        ax.grid(axis="y", alpha=.22)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(RESULTS / "loss.png", dpi=180)
    plt.close(fig)


def replay(run):
    record = next(row for row in json.loads((DATA / "manifest.json").read_text())["scenes"]
                  if row["scene"] == "movi_4")
    path = DATA / record["path"]
    scene = load_scene(path, 128)
    impact = record["impact_frame"]
    trace(scene, MeshMeasurements(path), record["scene"], "impact", impact-8, impact+40,
          record["pair"], 128, load_response(RESULTS / run / "best.pt"),
          RESULTS / f"movi_4-{run}.mp4", impact)


def impulse_figure():
    methods = (("released", "6 scenes, epoch 18"), ("expanded_best", "64 scenes"),
               ("full_best", "960 scenes"))
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 4.1), sharex=True, sharey=True,
                             constrained_layout=True)
    records = []
    for method, _ in methods:
        with (RESULTS / "extension" / f"{method}_impulses.csv").open() as source:
            records.append(list(csv.DictReader(source)))
    maximum = max(float(r[k]) for rows in records for r in rows for k in ("gt_j_Ns", "pred_pair_j_Ns")) * 1.1
    for ax, rows, (_, title) in zip(axes, records, methods):
        ref = np.array([float(r["gt_j_Ns"]) for r in rows])
        pred = np.array([float(r["pred_pair_j_Ns"]) for r in rows])
        edges = np.array([int(r["edges"]) for r in rows])
        for mask, label, color in [(edges>0, "Candidate present", "#236480"),
                                   (edges==0, "Missing candidate", "#b35531")]:
            ax.scatter(ref[mask], pred[mask], s=10, alpha=.5, color=color, label=label)
        ax.plot([0, maximum], [0, maximum], color="#5e6263", ls=":", lw=1.2)
        ax.set(xscale="symlog", yscale="symlog", xlabel="Inferred magnitude (N·s)",
               xlim=(-.05, maximum), ylim=(-.05, maximum), title=title)
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Predicted magnitude (N·s)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    fig.suptitle("Pair impulse at the observed pre-impact state · additional 104 test scenes")
    fig.savefig(RESULTS / "impact-magnitudes.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=["curves", "replay", "impulses"])
    parser.add_argument("--run", choices=["expanded", "full"], default="full")
    args = parser.parse_args()
    if args.figure == "curves":
        curves()
    elif args.figure == "impulses":
        impulse_figure()
    else:
        replay(args.run)
