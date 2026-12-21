"""One command from static views to target rollouts, using existing probe recordings."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def pipeline(source, out, *, weights=None, raw=None, run=subprocess.run):
    if (weights is None)==(raw is None):
        raise ValueError("choose fresh generation or a cached capture")
    if out.exists():
        raise FileExistsError(out)
    here = Path(__file__).resolve().parent
    def stage(script,*args):
        run([sys.executable,"-Bu",str(here/script),*map(str,args)],check=True,
            env=dict(os.environ,HF_HUB_OFFLINE="1"))
    if raw is None:
        raw = out.with_name(out.name+"-capture")
        stage("rgbd_capture.py",raw)
        for i in ("0","1"):
            for name,model in (("sam","sam"),("shape","hy")):
                stage("../mesh_world/reconstruct.py",name,raw/i,"--weights",weights/model)
    for name in ("build","plan","execute","summary","feedback"):
        stage("mesh_task.py",name,raw,source,out)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path,help="M1.2 exploration recordings and benchmark")
    p.add_argument("out",type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--weights",type=Path)
    g.add_argument("--raw",type=Path)
    pipeline(**vars(p.parse_args()))
