"""Private comparisons after public forecasts have been sealed."""
import json
from pathlib import Path
import sys
import numpy as np

from p17_forecast import public, forecast
from p17_groups import orient, truth, collision, boundary
from p17_reference import protocol, replay
from p17_window import digest

CASES = [protocol(dx) for dx in (.018, -.018)]


def assess(root, private, groups, sealed, pin, dest):
    results = json.loads(Path(sealed).read_text())
    if digest(results) != pin:
        raise ValueError("public predictions changed")
    saved, start = public(root)
    g = json.loads(Path(private).read_text())
    for name in ("T-T","P-T","T-E","carry"):
        log = [json.loads(x) for x in (Path(groups)/(name+".jsonl")).read_text().splitlines()]
        exact, geometry = name.startswith("T-"), name.endswith("-T")
        origin = boundary(start, g, exact, geometry)
        asset = collision(saved,g) if geometry else saved
        for row in log:
            if "mapped_truth" in row:
                x, loss, suffix = row["mapped_truth"], row["loss"], "T"
            elif "theta" in row:
                x, loss, suffix = row["theta"], row["final"], "L"
            else:
                continue
            results[name+"-"+suffix] = dict(loss=loss, cases=[forecast(asset, origin, x, c) for c in CASES])
    target = [np.asarray(replay(c)[1]) for c in CASES]
    summary = {}
    for key, result in results.items():
        scores = []
        for cmd, pred, actual in zip(CASES, result["cases"], target, strict=True):
            if pred["commands"] != digest(cmd):
                raise ValueError("intervention mismatch")
            error = np.linalg.norm(np.asarray(pred["xy"])-actual, axis=1)*1000
            scores.append(dict(rms_mm=float(np.sqrt(np.mean(error**2))), end_mm=float(error[-1])))
        angle = 0 if key[2:4] == "T-" else -g["yaw"]
        deviation = orient(np.array(result["cases"][0]["theta"]), angle)-truth(g)
        summary[key] = dict(video=result["loss"], errors=scores, parameter_delta=deviation.tolist())
        print(key, result["loss"], scores, flush=True)
    with open(dest, "x") as f:
        json.dump(dict(summary=summary, predictions=results, target=[t.tolist() for t in target]),
                  f, allow_nan=False)


if __name__ == "__main__":
    if sys.argv[1] == "commands":
        with open(sys.argv[2],"x") as f:
            json.dump(CASES,f)
    else:
        assess(*sys.argv[1:])
