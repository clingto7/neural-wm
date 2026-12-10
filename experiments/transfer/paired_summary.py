"""Summarize same-event sensitivity and autonomous error for three frozen models."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.dynamics.evaluate import write_csv
from experiments.transfer.density import RESULTS


def collect(path, dataset):
    with path.open() as stream:
        for r in csv.DictReader(stream):
            if r["count"] in ("512", "1024"):
                key = (r["scene"], r["frame"], r["pair"])
                dataset[r.get("mode", "frozen"), r["count"]][key] = r


def summarize(output):
    events, windows = defaultdict(dict), defaultdict(dict)
    for target, label in ((events, "events"), (windows, "rollouts")):
        collect(RESULTS / f"density-{label}.csv", target)
        collect(output / f"paired-{label}.csv", target)
    rows = []
    for mode in ("frozen", "single", "dual"):
        low, high = (events[mode, n] for n in ("512", "1024"))
        assert low.keys() == high.keys() == events["frozen", "512"].keys() and len(low) == 399
        # Absolute vector disagreement normalized by the observed impulse magnitude.
        gaps = []
        for key in low:
            delta = [float(high[key][f"pred_pair_j_{axis}_Ns"]) - float(low[key][f"pred_pair_j_{axis}_Ns"])
                     for axis in "xyz"]
            gaps.append(np.linalg.norm(delta) / float(low[key]["gt_j_Ns"]))
        for n in ("512", "1024"):
            group = windows[mode, n]
            assert group.keys() == windows["frozen", "512"].keys() and len(group) == 118
            rows.append(dict(mode=mode, count=n, median_relative_density_gap=np.median(gaps),
                             mean_impulse_error_Ns=np.mean([float(r["pair_vector_Ns"]) for r in events[mode, n].values()]),
                             mean_position_cm=np.mean([float(r["mean_cm"]) for r in group.values()]),
                             mean_rotation_rad=np.mean([float(r["mean_rotation_rad"]) for r in group.values()])))
    write_csv(output / "paired-summary.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    summarize(parser.parse_args().output)
