"""Relay only public exploration messages to a dedicated compute worker."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

PREFIX = "M4-RPC "


def worker(panda, root, fixed):
    wire = sys.stdout
    def send(**fields):
        print(PREFIX+json.dumps(fields, allow_nan=False), file=wire, flush=True)

    class Client:
        def call(self,op,**fields):
            send(op=op,**fields)
            return json.loads(sys.stdin.readline())

    with contextlib.redirect_stdout(sys.stderr):
        from m4_probe import explore
        out = Path(tempfile.mkdtemp(prefix="m4relay.",dir=root))
        print(out,file=sys.stderr,flush=True)
        explore(Client(),panda,out,fixed=fixed)
        send(op="finish", snapshot=(out/"frozen.json").read_text())


def relay(client,out,command):
    with (out/"compute.log").open("x") as log, subprocess.Popen(
            command,stdin=-1,stdout=-1,stderr=log,text=True) as proc:
        try:
            tag = None
            for line in proc.stdout:
                if not line.startswith(PREFIX):
                    print(line,file=log,end="")
                    continue
                request = json.loads(line[len(PREFIX):])
                op = request["op"]
                if op == "finish":
                    raw = request["snapshot"].encode()
                    if not tag or hashlib.sha256(raw).hexdigest()!=tag:
                        raise ValueError("unbound model")
                    (out/"frozen.json").write_bytes(raw)
                    snapshot = json.loads(raw)
                    if proc.wait(timeout=30):
                        raise RuntimeError("worker failed")
                    from m32 import snapshot as pack
                    return [pack(snapshot["world"],b) for b in snapshot["beliefs"]]
                if tag or op not in ("sense","trajectory","end_exploration"):
                    raise ValueError("unauthorized phase")
                reply = client.call(**request)
                if op=="end_exploration":
                    tag = request["snapshot_sha256"]
                    (out/"brief.json").write_text(json.dumps(reply))
                print(json.dumps(reply,allow_nan=False),file=proc.stdin,flush=True)
            raise RuntimeError("compute stream interrupted")
        finally:
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panda",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--fixed",action="store_true")
    worker(**vars(p.parse_args()))
