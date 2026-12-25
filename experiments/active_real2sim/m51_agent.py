"""Trusted M5.1 exploration broker. Only hand off the public directory."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import m4_sandbox
from m51_dev import save, decide
from target_client import TargetClient

HERE = Path(__file__).resolve().parent

CAPS = ("version robot units sensors modes joint_order limits_rad velocity_limit_rad_s "
        "workspace_m tick_s max_chunk_ticks max_points").split()


def observation(row):
    return {k: row[k] for k in ("frame", "encoder", "top", "wrist")}


def packet(cap, row):
    if cap["version"] != "m5.1" or row["frame"] != 0:
        raise ValueError("expected M5.1 reset")
    return dict(capabilities={k: cap[k] for k in CAPS if k in cap}, initial=observation(row))


def session(root, seed, program):
    cmd = [sys.executable, "-B", str(HERE/"m5_station.py"), "--version", "m5.1",
           "--profile", "B", "--split", "dev", "--seed", seed,
           "--panda", os.environ["M4_PANDA"], "--audit", "station.audit"]
    save(root/"station.json", cmd)
    with (root/"station.log").open("x") as log, subprocess.Popen(
            cmd, cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=log, text=True) as proc:
        client = TargetClient(proc.stdout, proc.stdin)
        try:
            scene = packet(client.call("capabilities"), client.call("sense"))
            if program is None:
                save(root.parent/"public/scene.json", scene)
            else:
                if scene != json.loads((root.parent/"public/scene.json").read_text()):
                    raise ValueError("reset differs from handoff")
                m4_sandbox.probe(root/"station.json", root/"station.audit")
                save(root/"permissions.json", dict(probe="passed", allowed=["trajectory"]))
                action = decide(root, program.read_text(), scene)
                reply = client.call(**action)
                save(root/"reply.json", reply)
                if not reply.get("ok"):
                    raise ValueError("rejected trajectory")
                time.sleep(reply["through"]/1000 + .05)
                row = client.call("sense")
                if row.get("frame") != reply["through"]:
                    save(root/"interrupted.json", row)
                    raise ValueError("trajectory incomplete")
                save(root/"actual.json", observation(row))
        finally:
            proc.stdin.close()
            proc.stdout.read()
    if proc.returncode:
        raise RuntimeError("station failed")


def main():
    directory, mode, value = sys.argv[1:]
    base = Path(directory).resolve()
    if mode == "pack":
        base.mkdir(mode=0o700)
        public = base/"public"
        public.mkdir()
        for name in ("m4_sandbox.py", "m51_dev.py", "m51_input.md"):
            shutil.copyfile(HERE/name, public/name)
        save(base/"seed.json", value)
        root, seed, program = base/"capture", value, None
    elif mode == "run":
        root, seed, program = base/"trial", json.loads((base/"seed.json").read_text()), Path(value)
    else:
        sys.exit("DIRECTORY pack SEED | DIRECTORY run PROGRAM")
    root.mkdir()
    tempfile.tempdir = str(root)
    try:
        session(root, seed, program)
    except Exception as exc:
        if not (root/"failure.json").exists():
            save(root/"failure.json", str(exc))
        raise


if __name__ == "__main__":
    main()
