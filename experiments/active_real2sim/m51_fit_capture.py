"""Fixed M5.1 B/dev/24 evaluation sweep. No parameters from fitting."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from m51_scene import estimate, probe
from target_client import TargetClient

VERSION = "m51-dev24-shorter-v1"


def intervention(saved):
    actions = probe(saved)
    actions[-1]["points"][0]["target"][1] -= .025
    return actions


def capture(directory):
    root = Path(directory).resolve()
    root.mkdir()
    panda = os.environ["M4_PANDA"]
    command = [sys.executable, "-B", str(Path(__file__).resolve().with_name("m5_station.py")),
               "--panda", panda, "--version", "m5.1", "--profile", "B",
               "--split", "dev", "--seed", "24", "--audit", str(root/"private.audit")]
    with (root/"station.log").open("x") as log, subprocess.Popen(
            command, cwd=root, stdin=-1, stdout=-1, stderr=log, text=True) as proc:
        try:
            client = TargetClient(proc.stdout, proc.stdin)
            if client.call("capabilities")["version"] != "m5.1":
                raise ValueError("wrong station")
            first = client.call("sense")
            saved = estimate(first, panda)
            actions = intervention(saved)
            rows = [dict(frame=0, encoder=first["encoder"])]
            video = [dict(frame=0, top=first["top"])]
            for action in actions:
                reply = client.call(**action)
                if not reply.get("ok"):
                    raise ValueError(reply)
                deadline = time.monotonic()+15
                while rows[-1]["frame"] < action["points"][-1]["frame"]:
                    time.sleep(.009)
                    row = client.call("sense")
                    if "frame" not in row or time.monotonic() > deadline:
                        raise RuntimeError("incomplete sweep")
                    rows.append(dict(frame=row["frame"], encoder=row["encoder"]))
                    if "top" in row and row["top"]["time_s"] != video[-1]["top"]["time_s"]:
                        video.append(dict(frame=row["frame"], top=row["top"]))
        finally:
            proc.stdin.close()
            proc.stdout.read()
            if proc.wait():
                raise RuntimeError("station failed")
    ticks = [round(r["encoder"]["time_s"]*1000) for r in rows]
    gap = max(b-a for a, b in zip(ticks, ticks[1:]))
    data = dict(intervention=VERSION, saved=saved, actions=actions, rows=rows, longest_ms=gap)
    (root/"public.json").write_text(json.dumps(data, allow_nan=False))
    (root/"top.json").write_text(json.dumps(video, allow_nan=False))
    print(VERSION, gap, "ms")
    if gap > 200:
        raise ValueError("encoder gap exceeds limit")


if __name__ == "__main__":
    capture(sys.argv[1])
