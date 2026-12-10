"""Requery recorded validation impact states at multiple primitive densities."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

from experiments.dynamics.evaluate import write_csv
from experiments.dynamics.physics import graph
from experiments.dynamics.scene import load_scene


def run(root, results):
    scenes=defaultdict(list)
    with (results/"events.csv").open() as stream:
        for record in csv.DictReader(stream):
            if record["mode"]=="original":
                scenes[record["scene"]].append(record)
    rows=[]
    for name, records in scenes.items():
        for count in (128,256,512):
            scene=load_scene(root/"validation"/f"{name}.npz",count,root/"meshes")
            for r in records:
                a,b=map(int,r["pair"].split(","))
                g=graph(scene.bodies,scene.state(int(r["frame"])),scene.margin,scene.gravity)
                n=int(((g.owner[g.i]==a)&(g.owner[g.j]==b)).sum())
                if count==128 and n!=int(r["edges"]):
                    raise ValueError(f"baseline mismatch {name}")
                rows.append(dict(scene=name,frame=r["frame"],pair=r["pair"],shapes=r["shapes"],
                                 group=r["group"],count=count,edges=n))
    write_csv(results/"coverage.csv",rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("results",type=Path)
    args=parser.parse_args()
    run(args.data,args.results)
