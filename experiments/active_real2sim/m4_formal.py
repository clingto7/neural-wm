"""Private sealed paired launcher. One process per method and object-task session."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

from m4_lock import protocol, revision, verify, lock
from m4_package import digest


METHODS = ["active-side","pin-ppo","operator"]


def run(args):
    root = args.root.resolve()
    plan = protocol(revision(),args.panda,METHODS[0],METHODS[1:])
    if args.prepare:
        print(lock(root,plan))
        return
    tag = verify(root,args.receipt,plan)
    if not (args.worker and args.pin_python and args.evaluation):
        raise ValueError("missing compute or evaluation input")
    results = root/"sessions"
    results.mkdir()
    def lane(methods):
        for entry in plan["entries"]:
            for task in ("pose","region"):
                for method in methods:
                    name = f"{entry}-{task}-{method}"
                    folder = results/name
                    common = ["--task",task,"--entry",str(entry)]
                    if method == "operator":
                        cmd = ["m4_workspace_demo.py",folder,"--panda",args.panda,"--operator",
                               "--evaluation",args.evaluation,"--pilot",root/"fixture","--fixture-sha",tag]
                    else:
                        cmd = ["m4_system.py",args.panda,folder,"--suite",root/"fixture","--digest",tag,
                               "--retries","1"]
                        cmd += ["--worker",args.worker,"--side"] if method=="active-side" else [
                                "--pin-python",args.pin_python]
                    t = time.monotonic()
                    with (results/(name+".log")).open("xb") as log:
                        child = subprocess.run([sys.executable,"-B",*cmd,*common],stdin=-3,
                                               stdout=log,stderr=subprocess.STDOUT,
                                               cwd=Path(__file__).resolve().parent)
                    record = dict(code=child.returncode,seconds=time.monotonic()-t,
                                  hashes={p.name:digest(p) for p in folder.iterdir()
                                          if p.is_file() and p.name!="MUJOCO_LOG.TXT"} if folder.exists() else {})
                    (results/(name+".json")).write_text(json.dumps(record))
                    print(name,child.returncode,round(record["seconds"],2),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lane,[METHODS[:1],METHODS[1:]]))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("panda",type=Path)
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--receipt")
    p.add_argument("--evaluation",type=Path)
    p.add_argument("--pin-python",type=Path)
    p.add_argument("--worker")
    run(p.parse_args())
