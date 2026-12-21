"""Equal-weight paired second-action replay, including exact uniform expectation."""
import json
from pathlib import Path
import sys
import numpy as np
from joint import TEST, N


def summarize(root):
    choices = list(map(json.loads,(root/"choices.jsonl").read_text().splitlines()))
    rows = list(map(json.loads,(root/"scores.jsonl").read_text().splitlines()))
    assert len(choices) == N and len(rows) == N*len(TEST)*3
    assert all(c["case"] == i for i,c in enumerate(choices))
    print("method mm deg mu_mae com_mm | mm by object")
    for mode in ("first","right","left","uniform","prior","active"):
        scores = []
        for i, choice in enumerate(choices):
            options = {"first":[0], "right":[1], "left":[2], "uniform":[1,2],
                       "prior":[choice["prior"]["index"]],
                       "active":[choice["active"]["index"]]}[mode]
            selected = [r for r in rows if r["case"] == i and r["option"] in options]
            assert sorted((r["option"],r["test"]) for r in selected) == [
                (o,j) for o in options for j in range(len(TEST))]
            scores.append(np.mean([[r[k] for k in ("mm","deg","mu_error","com_mm")]
                                   for r in selected], axis=0))
        assert np.isfinite(scores).all()
        print(mode, *np.round(np.mean(scores,axis=0),4), "|", *np.round(np.array(scores)[:,0],3))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
