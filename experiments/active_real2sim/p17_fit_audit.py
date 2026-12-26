"""Reconstruct every accepted step from its logged gradient, independent of optimization."""
import json
from pathlib import Path
import sys
import numpy as np
import m32


def audit(file):
    header, *steps, result = [json.loads(line) for line in Path(file).read_text().splitlines()]
    if header["names"] != list(m32.NAMES) or len(set(header["pins"])) != 2 or not steps:
        raise ValueError("incomplete learning trace")
    x = np.asarray(header["initial"])
    loss = result["initial"]
    for row in steps:
        np.testing.assert_array_equal(x, row["old"])
        np.testing.assert_allclose(row["before"], loss, atol=1e-10, rtol=0)
        g = np.asarray(row["scaled_gradient"])
        if not np.isfinite(g).all() or set(np.flatnonzero(g))-set(header["active"]):
            raise ValueError("invalid or frozen update")
        for i, trial in enumerate(row["trials"]):
            if (trial["loss"] < loss-1e-12) != trial["accepted"]:
                raise ValueError("acceptance mismatch")
            if trial["accepted"]:
                if i != len(row["trials"])-1:
                    raise ValueError("continued after acceptance")
                x = x-np.asarray(header["scale"])*trial["radius"]*g/np.linalg.norm(g)
                loss = trial["loss"]
        np.testing.assert_allclose(x, row["new"], atol=1e-14, rtol=0)
    np.testing.assert_allclose(result["theta"], x, atol=1e-14, rtol=0)
    np.testing.assert_allclose(result["final"], loss, atol=1e-10, rtol=0)
    changed = set(np.flatnonzero(x != header["initial"]))
    if not (changed & set(range(10)) and changed & set(range(10,14)) and loss < result["initial"]):
        raise ValueError("no demonstrated multi-family descent")
    return dict(file=Path(file).name, changed=len(changed), initial=result["initial"],
                final=loss, trials=[len(r["trials"]) for r in steps])


if __name__ == "__main__":
    for mode in ("all", "subset"):
        for i in range(2):
            print(audit(Path(sys.argv[1])/f"{mode}-{i}.jsonl"))
