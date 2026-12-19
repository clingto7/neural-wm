"""Local Mac orchestrator. Radar executes only published inference and fitting code."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from reconstruct import digest

BASE = Path(__file__).resolve().parent
REMOTE = "ws/neural-wm-runs/mesh-v2"
OPTS = [
    "-o",
    "BatchMode=yes",
    "-o",
    "ClearAllForwardings=yes",
    "-o",
    "ConnectTimeout=10",
]
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"


def call(*args, timeout=600):
    subprocess.run(args, cwd=BASE, timeout=timeout, check=True)


class Radar:
    def __init__(self):
        self.job = f"{REMOTE}/h1/{uuid4().hex}"
        self.exec(
            'mkdir -p "$J"; df -h .; nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv'
        )

    def exec(self, command):
        call(
            "ssh",
            *OPTS,
            "radar",
            f"""set -e
D="$HOME/{REMOTE}"
J="$HOME/{self.job}"
P="$HOME/ws/.venvs/mesh/bin/python"
cd "$D/code/experiments/mesh_world"
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
{command}""",
        )

    def send(self, path):
        call("scp", *OPTS, "-r", path, f"radar:{self.job}/")

    def get(self, name, dest):
        call("scp", *OPTS, f"radar:{self.job}/{name}", dest)


def build(input_path, folder):
    start = time.monotonic()
    folder.mkdir(parents=True, exist_ok=False)
    obs = folder / "observations.npz"
    shutil.copyfile(input_path, obs)
    r = Radar()
    r.send(obs)
    r.exec(
        '"$P" -Bu reconstruct.py sam "$J" --weights "$D/models/sam" && "$P" -Bu reconstruct.py shape "$J" --weights "$D/models/hy"'
    )
    for name in ("input.png", "sam.npz", "raw.glb"):
        r.get(name, folder)
    call(
        BLENDER,
        "-b",
        "-t",
        "4",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "-P",
        "simplify.py",
        "--",
        "--cup",
        folder,
    )
    call(sys.executable, "-B", "register_solid.py", folder)
    built = time.monotonic()
    r.send(folder / "cup.npz")
    r.exec("""for i in 0 2; do "$P" -Bu incremental.py "$J" "$J" "$i"; done""")
    for i in [0, 2]:
        r.get(f"{i}.json", folder)
    (folder / "build.json").write_text(
        json.dumps(
            {
                "input": digest(obs),
                "job": r.job,
                "build_s": built - start,
                "fit_s": time.monotonic() - built,
            }
        )
    )


def drop(input_path, folder, finish):
    """Build every observed entity before fitting local normal compliance."""
    import numpy as np

    from instances import discover

    folder.mkdir(parents=True, exist_ok=False)
    obs = folder / "observations.npz"
    shutil.copyfile(input_path, obs)
    _, _, seeds = discover(np.load(obs))
    r = Radar()
    r.send(obs)
    r.exec('"$P" -Bu instances.py "$J" "$D/models"')
    for i in range(len(seeds)):
        entity = folder / f"entity-{i}"
        entity.mkdir()
        for name in ("input.png", "sam.npz", "raw.glb"):
            r.get(f"{entity.name}/{name}", entity)
        call(
            BLENDER,
            "-b",
            "-t",
            "4",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "-P",
            "simplify.py",
            "--",
            "--cup",
            entity,
        )
    for stage in ("free_pose.py", "compliant.py", "toy_video.py"):
        call(sys.executable, "-Bu", stage, folder)
    if finish:
        generate(folder)


def generate(folder):
    start = time.monotonic()
    r = Radar()
    r.send(folder / "video")
    r.exec('"$P" -Bu eden.py "$J" --weights "$D/models/eden"')
    r.get("eden.mp4", folder)
    call(
        "ffmpeg", "-v", "error", "-xerror", "-i", folder / "eden.mp4", "-f", "null", "-"
    )
    (folder / "generation.json").write_text(
        json.dumps(
            {
                "job": r.job,
                "proxy": digest(folder / "proxy.mp4"),
                "output": digest(folder / "eden.mp4"),
                "seconds": time.monotonic() - start,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--drop",
        action="store_true",
        help="Multi-instance normal compliance from one 31-frame release clip",
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--finish",
        action="store_true",
        help="Render and refine the default push from a new h1/<asset> reconstruction",
    )
    args = parser.parse_args()
    folder = args.folder.resolve()
    if args.drop:
        drop(args.input.resolve(), folder, args.finish)
        sys.exit(0)
    if args.finish and (
        folder.parent.name != "h1" or folder.name not in ("puck", "wedge", "taper")
    ):
        parser.error("--finish expects a new h1/{puck,wedge,taper} directory")
    build(args.input.resolve(), folder)
    if args.finish:
        call(sys.executable, "-Bu", "studio.py", folder.parent.parent, folder.name)
