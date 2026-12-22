"""Emit a two-segment workstation scan or serve its JSONL endpoint."""
import argparse
import json
import sys
from pathlib import Path


def example():
    # Absolute workstation coordinates. Approach above the table before descending.
    for targets in ([(1200, [.04, -.16, .19]), (2200, [.04, -.16, .030])],
                    [(1800, [.04, -.04, .030]), (2200, [.04, -.04, .19])]):
        yield dict(op="trajectory", level="L1", waypoints=[
            dict(steps=n, target=p) for n, p in targets])
        yield {"op": "observe"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("example")
    server = commands.add_parser("serve")
    server.add_argument("--panda", type=Path, required=True)
    server.add_argument("--audit", type=Path, required=True)
    server.add_argument("--budget-s", type=float, default=7.4)
    args = parser.parse_args()
    if args.command == "example":
        for request in example():
            print(json.dumps(request))
        return

    from m21_panda import PandaRig
    from m21_server import serve
    from m23_trajectory import PandaPlant, Trajectories
    rig = PandaRig(args.panda)
    trajectory = Trajectories(PandaPlant(rig), args.budget_s)
    with args.audit.open("x") as audit:
        serve(rig, sys.stdin, sys.stdout, audit, extensions=trajectory.extensions())


if __name__ == "__main__":
    main()
