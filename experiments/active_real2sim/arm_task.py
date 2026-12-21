"""Simulated Panda benchmark. Private target data only in capture and execution."""
import json
from pathlib import Path
import sys
import numpy as np
from panda import Panda
from protocol import commands
from multi_push import SHAPES, PROBES, probe, stroke, BANK, planar, summary, validate


def capture(path,source,root):
    root.mkdir(exist_ok=False)
    with (root/"tracking.jsonl").open("x") as f:
        for shape in SHAPES:
            folder = root/shape
            folder.mkdir()
            for i in range(2):
                theta = np.load(source/shape/f"private-{i}.npy")
                arm = Panda(path,shape,theta)
                try:
                    for j in range(len(PROBES)):
                        start,action = probe(j)
                        clip,_,q,xyz,audit,video = arm.simulate(
                            start,commands(start,action),record=True,wide=i==0 and j==0)
                        clip.save(folder/f"{i}-{j}.npz")
                        np.savez(folder/f"{i}-{j}-arm.npz",joints=q,tcp=xyz)
                        if video:
                            np.save(folder/"overview.npy",video)
                        row = dict(shape=shape,case=i,probe=j,**audit)
                        print(json.dumps(row,allow_nan=False),file=f,flush=True)
                        print(row,flush=True)
                finally:
                    arm.close()
                    arm.references.cache_clear()


if __name__=="__main__":
    stage,path,source,root = sys.argv[1:]
    if stage=="capture":
        capture(Path(path),Path(source),Path(root))
