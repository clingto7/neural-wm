"""Audit the fixed M0.4 sweep structure and print paired, equal-weight means."""
import json
from pathlib import Path
import sys
import numpy as np
from belief import GRID
from joint import TRAIN, TEST, N


def summarize(root):
    fits = list(map(json.loads, (root / "fits.jsonl").read_text().splitlines()))
    assert [(r["case"], r["round"]) for r in fits] == [
        (i,j+1) for i in range(N) for j in range(len(TRAIN))]
    totals = np.zeros((N, len(GRID)))
    for row in fits:
        i = row["case"]
        current = np.asarray(row["grid_loss"])
        fresh = current - totals[i]
        assert np.isfinite(current).all() and fresh.min() >= 0
        np.testing.assert_array_equal(GRID[current.argmin()], row["cumulative"])
        np.testing.assert_array_equal(GRID[fresh.argmin()], row["latest"])
        assert row["mean_loss"] * row["round"] <= current.min() + 1e-6
        totals[i] = current
    rows = list(map(json.loads, (root / "scores.jsonl").read_text().splitlines()))
    groups = [("prior", 0), ("oracle_physics", 0)] + [
        (method, j+1) for j in range(len(TRAIN))
        for method in ("latest", "cumulative", "estimate")]
    pairs = [(i,j) for i in range(N) for j in range(len(TEST))]
    assert len(rows) == len(groups)*len(pairs)
    print("method round mm deg mu_mae com_mm")
    for method, n in groups:
        batch = [r for r in rows if (r["method"],r["round"]) == (method,n)]
        assert sorted((r["case"],r["action"]) for r in batch) == pairs
        metrics = np.array([[r[k] for k in ("mm","deg","mu_error","com_mm")] for r in batch])
        assert np.isfinite(metrics).all()
        print(method, n, *np.round(metrics.mean(axis=0), 5))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
