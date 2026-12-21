"""Operator CLI. The current directory is a fresh, per-episode public mailbox."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time


def publish(path,data):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(json.dumps(data,allow_nan=False).encode())
    try:
        os.link(f.name,path)  # exclusive even for concurrent submissions
    finally:
        os.unlink(f.name)


def submit(root,step,action):
    packet = json.loads((root/f"obs-{step}.json").read_text())
    if packet["step"]!=step or action not in [-1]+[r[0] for r in packet["options"]]:
        raise ValueError("unavailable action or step")
    publish(root/f"act-{step}.json",action)


def observe(root):
    for step in range(5):
        if (root/"done.json").exists():
            return json.loads((root/"done.json").read_text())
        if not (root/f"act-{step}.json").exists():
            path = root/f"obs-{step}.json"
            return json.loads(path.read_text()) if path.exists() else {"pending":step}
    raise RuntimeError("budget exceeded")


if __name__=="__main__":
    root = Path.cwd()
    if len(sys.argv)==3:
        submit(root,int(sys.argv[1]),int(sys.argv[2]))
    elif len(sys.argv)!=1:
        raise SystemExit("python3 vip_client.py [STEP ACTION]")
    deadline = time.monotonic()+90
    while True:
        data = observe(root)
        if "pending" not in data or time.monotonic()>deadline:
            print(json.dumps(data))
            break
        time.sleep(.25)
