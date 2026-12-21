"""Report every training/test registration pairing without selecting on test."""
import json
from pathlib import Path
import sys
import numpy as np
from joint import N, TRAIN, TEST


def summarize(root):
    rows = list(map(json.loads, (root/"scores.jsonl").read_text().splitlines()))
    groups = {}
    for r in rows:
        k = (r["method"],r["fit"],r["test"],r["round"])
        pair = (r["case"],r["action"])
        group = groups.setdefault(k,{})
        assert pair not in group
        group[pair] = [r[m] for m in ("mm","deg","mu_error","com_mm")]
    assert len(groups) == 4 + 3*4*len(TRAIN)
    print("method fit test round mm deg mu_mae com_mm")
    for k in sorted(groups):
        g = groups[k]
        assert set(g) == {(i,j) for i in range(N) for j in range(len(TEST))}
        a = np.array(list(g.values()))
        assert np.isfinite(a).all()
        print(*k, *np.round(a.mean(axis=0),4))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
