"""Development launcher for exploration, identification and deployment in one session."""
import argparse
import json
from pathlib import Path
import subprocess
import shlex
import sys
import time

from m4_eval import evaluate
from m4_mpc_demo import package
from m4_package import deploy, digest
from m4_relay import relay
from m4_world import export, World
from target_client import TargetClient


def method(client, panda, out, fixed, pushes, cases, retries, remote=None, side=False):
    if remote:
        models = relay(client,out,shlex.split(remote)+(["--fixed"] if fixed else []))
    else:
        from m4_probe import explore
        models = explore(client,panda,out,fixed=fixed)
    task = json.loads((out/"brief.json").read_text())
    export(models[0],panda,out/"estimate")
    world = World(out/"estimate")
    try:
        tag = package(world,out,pushes,side=side)
    finally:
        world.close()
    (out/"digest").write_text(tag+"\n")
    with (out/"actions").open("x") as actions:
        for index in range(cases*(1+retries)):
            try:
                reply = deploy(client,out/"package.zip",tag,task,
                               retry=None if index<cases else index%cases,
                               record=lambda r: print(json.dumps(r),file=actions,flush=True))
            except RuntimeError as error:
                if str(error) != "station rejected command or attempt expired":
                    raise
                print(json.dumps(dict(index=index, error=str(error))),file=actions,flush=True)
                continue
            if reply.get("phase") == "terminated":
                break


def run(args):
    out = args.out.resolve()
    out.mkdir()
    t = time.monotonic()
    panda = args.panda.resolve()
    cmd = [sys.executable,"-B",str(Path(__file__).with_name("m24_life_demo.py").resolve()),
           "serve","--m4","--realtime","--panda",str(panda),"--profile","B",
           "--task",args.task,"--seed","24","--budget-s","16","--cases","3","--audit",str(out/"audit")]
    cases = 3
    if args.suite:
        from m4_suite import select
        suite,_ = select(args.suite,args.digest,args.entry,args.task)
        cases = suite["cases"]
        if suite["budget_s"] != 16 or args.retries >= suite["k"]:
            raise ValueError("protocol mismatch")
        cmd.extend(["--suite",str(args.suite.resolve()),"--digest",args.digest,"--entry",str(args.entry)])
    with subprocess.Popen(cmd,cwd=out,stdin=-1,stdout=-1,text=True) as station:
        try:
            client = TargetClient(station.stdout,station.stdin)
            if args.pin_python:
                from pinwm_system import method as pin
                pin(client,panda,out,args.pin_python,cases,args.retries)
            else:
                method(client,panda,out,args.fixed,args.pushes,cases,args.retries,args.worker,args.side)
        finally:
            station.stdin.close()
        if station.wait(timeout=15):
            raise RuntimeError("station failed")
    with (out/"audit").open() as f:
        result = evaluate(map(json.loads,f))
    result.update(seconds=time.monotonic()-t,audit_sha256=digest(out/"audit"))
    (out/"evaluation.json").write_text(json.dumps(result,allow_nan=False))
    print(result["first_success_rate"],result["success_at_k"],result["seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panda",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--task",choices=["pose","region"],required=True)
    p.add_argument("--suite",type=Path)
    p.add_argument("--digest")
    p.add_argument("--entry",type=int,default=0)
    p.add_argument("--retries",type=int,choices=[0,1],default=0)
    p.add_argument("--pin-python",type=Path)
    p.add_argument("--side",action="store_true")
    p.add_argument("--worker",help="trusted compute command for public m4_relay protocol")
    p.add_argument("--fixed",action="store_true")
    p.add_argument("--pushes",type=int,choices=[0,1,2],default=2)
    run(p.parse_args())
