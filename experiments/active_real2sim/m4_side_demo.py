"""Run a development-only variant with a copy of the archived planner model."""
import argparse
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import m4_mpc_demo
from m4_package import freeze


def package(source, out, pushes):
    config = json.loads((source/"controller.json").read_text())
    world = json.loads((source/"world").read_text())
    if pushes != 2 or config["pushes"] != pushes or world["world"]["boxes_m"] != config["boxes"]:
        raise ValueError("expected the archived two-push estimate")
    src = out/"src"
    src.mkdir()
    for name in ("policy.json","estimate.mjb","world","controller.json"):
        shutil.copyfile(source/name,src/name)
    shutil.copyfile(Path(__file__).with_name("m4_mpc.py"),src/"m4_mpc.py")
    shutil.copyfile(Path(__file__).with_name("m4_side.py"),src/"policy.py")
    return freeze(src,out/"package.zip")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source","out","panda"):
        p.add_argument(name,type=Path)
    p.add_argument("--tasks",nargs="+",default=["pose","region"],choices=["pose","region"])
    a = p.parse_args()
    a.out.mkdir()
    # Use the original private harness unchanged. The only substitution in
    # this CLI process is the builder supplying the frozen development zip.
    with patch.object(m4_mpc_demo,"package",package):
        for task in a.tasks:
            m4_mpc_demo.trial(a.source,a.out.resolve()/task,a.panda.resolve(),24,3,2,task)
