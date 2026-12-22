"""Method-side reconstruction using only a public snapshot."""
import json
from m31_world import build

TASK = """
First view the raw images, then call reconstruct to build an executable object
model from the current public RGB-D pair. Inspect the reported surface coverage.
Change viewpoint with a safe small joint motion of your choice, inspect the
new images and reconstruct again. Compare both reconstructions. Keep the arm
above the table, do not claim object motion from a moving camera alone.
"""


class Reconstruction:
    def __init__(self, directory):
        self.directory = directory
        self.version = 0

    def __call__(self, frame):
        self.version += 1
        path = self.directory / f"{self.version}.jsonl"
        with path.open("x") as stream:
            print(json.dumps(frame, allow_nan=False), file=stream)
        try:
            model = build(path, self.directory / str(self.version))
        except ValueError:
            return dict(version=self.version, error="no reliable paired surface")
        self.world = model
        return dict(version=self.version, **{k: model[k] for k in (
            "origin_m", "cell_m", "boxes_m", "shared_cells", "recovered_cells",
            "time_s", "input_sha256")})
