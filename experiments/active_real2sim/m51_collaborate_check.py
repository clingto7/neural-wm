"""Local evaluator only. Run inside a fresh trial directory after review."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path.cwd()
    (root/"trial").mkdir()
    python = [sys.executable, "-B", "-m"]
    station = python + ["m5_station", "--version", "m5.1", "--profile", "B",
                        "--split", "dev", "--seed", "24", "--panda", os.environ["M4_PANDA"],
                        "--audit", "station.audit"]
    method = python + ["m51_collaborate", "execute", "capture24/public/scene.json"]
    with open("trial/station.log", "x") as log, subprocess.Popen(
            station, cwd=root/"trial", stdin=-1, stdout=-1, stderr=log) as proc:
        try:
            subprocess.run(method, stdin=proc.stdout, stdout=proc.stdin, check=True, timeout=300)
        finally:
            proc.stdin.close()
            proc.stdout.read()
    if proc.returncode:
        raise RuntimeError("station failed")


if __name__ == "__main__":
    main()
