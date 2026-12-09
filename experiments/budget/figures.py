"""Render learning curves against graph presentations and compare equal-budget widths."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(root):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for width, color in [(48, "#256985"), (96, "#a24a31")]:
        with (root / f"w{width}" / "curve.csv").open() as source:
            rows = list(csv.DictReader(source))
        exposures = [int(r["exposure"]) / 1e6 for r in rows]
        for ax, key in zip(axes, ("train_loss", "selection_loss", "additional10_loss")):
            losses = [float(r[key]) for r in rows]
            ax.plot(exposures, losses, label=f"width {width}", color=color, linewidth=1.5)
            if key == "selection_loss":
                best = losses.index(min(losses))
                ax.scatter(exposures[best], losses[best], marker="D", s=28, color=color)
    for ax, title in zip(axes, ("Training (online)", "Validation (2 selection scenes)",
                                "Validation (10 diagnostic scenes)")):
        ax.axvline(4562 * 128 / 1e6, color="#666", ls=":", lw=1.2)
        ax.set(title=title, xlabel="Training graph presentations (millions)")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("One-step loss")
    axes[0].legend(frameon=False)
    fig.savefig(root / "loss.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    render(parser.parse_args().checkpoint_root)
