"""Aggregate paired density events and windows; directions use shared nonzero predictions."""
import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.dynamics.evaluate import write_csv


def summarize(output):
    with (output / "density-events.csv").open() as stream:
        events = list(csv.DictReader(stream))
    with (output / "density-rollouts.csv").open() as stream:
        windows = list(csv.DictReader(stream))
    shared = {(r["scene"], r["frame"], r["pair"]) for r in events}
    shared -= {(r["scene"], r["frame"], r["pair"]) for r in events if float(r["pred_pair_j_Ns"]) < 1e-8}
    rows = []
    for group in ("all", "novel", "familiar"):
        for n in ("128", "256", "512", "1024"):
            def select(records):
                return [r for r in records if r["count"] == n and group in ("all", r["group"])]
            e, w = select(events), select(windows)
            angles = []
            for r in e:
                if (r["scene"], r["frame"], r["pair"]) not in shared:
                    continue
                truth, pred = [np.array([float(r[f"{tag}_{axis}_Ns"]) for axis in "xyz"])
                               for tag in ("gt_j", "pred_pair_j")]
                cosine = np.dot(truth, pred) / (np.linalg.norm(truth) * np.linalg.norm(pred))
                angles.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
            def values(records, field):
                return np.array([float(r[field]) for r in records])
            ratio = values(e, "pred_pair_j_Ns") / values(e, "gt_j_Ns")
            rows.append(dict(group=group, count=n, events=len(e), edges_present=sum(int(r["edges"]) > 0 for r in e),
                             median_impulse_ratio=np.median(ratio), mean_vector_error_Ns=np.mean(values(e, "pair_vector_Ns")),
                             shared_directions=len(angles), median_angle_deg=np.median(angles), windows=len(w),
                             mean_cm=np.mean(values(w, "mean_cm")), median_cm=np.median(values(w, "mean_cm")),
                             mean_rotation_rad=np.mean(values(w, "mean_rotation_rad")),
                             median_window_ms=1000*np.median(values(w, "elapsed_s"))))
    write_csv(output / "density-summary.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    summarize(parser.parse_args().output)
