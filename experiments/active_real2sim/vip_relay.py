"""Local only. Run a trusted simulator command with a fresh public mailbox."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from vip_client import publish


def relay(root,cmd):
    root.mkdir(mode=0o700)
    shutil.copyfile(Path(__file__).with_name("vip_client.py"),root/"vip_client.py")
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as child:
        try:
            final = None
            step = 0
            for line in child.stdout:
                if line.startswith("FINAL "):
                    final = json.loads(line[6:])
                    if set(final)!={"done","observed","goal"}:
                        raise ValueError("unexpected terminal observation")
                    continue
                if not line.startswith("OBS "):
                    print(line,end="",flush=True)
                    continue
                data = json.loads(line[4:])
                if set(data)!={"step","observed","goal","models","options"} or data["step"]!=step:
                    raise ValueError("invalid observation")
                publish(root/f"obs-{step}.json",data)
                print("published",step,flush=True)
                path = root/f"act-{step}.json"
                deadline = time.monotonic()+600
                while not path.exists():
                    if time.monotonic()>deadline or child.poll() is not None:
                        raise TimeoutError("no action or simulation ended")
                    time.sleep(.2)
                i = json.loads(path.read_text())
                if type(i)!=int or i not in [-1]+[r[0] for r in data["options"]]:
                    raise ValueError("invalid action")
                print(i,file=child.stdin,flush=True)
                step += 1
            if child.wait() or not step:
                raise RuntimeError("simulation failed")
            publish(root/"done.json",final or {"done":True})
        finally:
            if child.poll() is None:
                child.terminate()


if __name__=="__main__":
    relay(Path(sys.argv[1]),sys.argv[2:])
