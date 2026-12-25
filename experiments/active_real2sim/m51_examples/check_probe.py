"""Score a v2 trial using the same isolated perception on the endpoint."""
import json
import math
import sys
import tempfile
from pathlib import Path

from m4_sandbox import execute


def score(trial):
    source = Path(__file__).with_name("probe_v2.py").read_text()
    if source != (trial/"program.py").read_text():
        raise ValueError("expected v2")
    plan = json.loads((trial/"plan.json").read_text())
    predicted = plan["preview"]["expected"]
    packet = json.loads((trial/"input.json").read_text())
    packet["initial"] = json.loads((trial/"actual.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        result = execute(tmp, source, packet)
    if result["status"]:
        raise ValueError("endpoint measurement failed")
    measured = json.loads(result["stdout"])["parameters"]["initial_wrist"]
    if not predicted or not measured:
        return {"status": "missing"}
    return dict(status="observed", frame=packet["initial"]["frame"],
                centroid_error_px=math.dist(predicted["wrist_centroid_uv_px"], measured["centroid_uv"]),
                height_delta_mm=1000*(measured["height_p10_p50_p90_m"][1]-predicted["height_p50_m"]))


if __name__ == "__main__":
    print(json.dumps(score(Path(sys.argv[1])), allow_nan=False))
