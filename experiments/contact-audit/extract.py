"""Extract the audited window from the Hugging Face rows API response."""
import json
import sys
from pathlib import Path

row = json.loads(Path(sys.argv[1]).read_text())["rows"][0]["row"]
assert (row["scene"], row["split"], row["frame_rate"]) == ("movi_1", "train", 240)
sample = {k: row[k] for k in (
    "scene", "split", "size", "shape", "mass", "friction", "restitution",
    "frame_rate", "step_rate", "gravity", "recovered",
)}
sample["first_frame"] = 40
for key in ("positions", "quaternions", "velocities", "angular_velocities"):
    assert len(row[key]) == 480
    sample[key] = row[key][40:55]
print(json.dumps(sample, indent=1))
