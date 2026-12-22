"""Export development starts or replay a saved M32 estimate with MuJoCo on CPU."""
import argparse
import json
from pathlib import Path

from m32 import initialize, model_xml, snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("world", type=Path)
    demo.add_argument("out", type=Path)
    replay = commands.add_parser("replay")
    replay.add_argument("snapshot", type=Path)
    replay.add_argument("--steps", type=int, default=100)
    replay.add_argument("--tool-xyz", type=Path, help="JSON world metres, one xyz per step")
    args = parser.parse_args()
    if args.command == "demo":
        world = json.loads(args.world.read_text())
        args.out.mkdir(parents=True, exist_ok=True)
        for label, mass, opened in [("a", .2, ["table_friction"]),
                                    ("b", .4, ["mass", "tool_friction"])]:
            belief = initialize(world, mass=mass, opened=opened)
            saved = snapshot(world, belief)
            (args.out/f"{label}.json").write_text(json.dumps(saved, indent=2))
            (args.out/f"{label}.xml").write_text(model_xml(saved))
        return
    import mujoco
    import numpy as np
    model = mujoco.MjModel.from_xml_string(model_xml(json.loads(args.snapshot.read_text())))
    data = mujoco.MjData(model)
    if args.steps < 1:
        parser.error("--steps must be positive")
    track = None
    if args.tool_xyz:
        track = np.asarray(json.loads(args.tool_xyz.read_text()), dtype=float)
        if track.shape != (args.steps, 3) or not np.isfinite(track).all():
            parser.error("expected a finite xyz for every step")
    for run in range(2):
        mujoco.mj_resetData(model, data)
        for step in range(args.steps):
            if track is not None:
                data.mocap_pos[0] = track[step]
            mujoco.mj_step(model, data)
        state = data.qpos.tolist() + data.qvel.tolist()
        if not np.isfinite(state).all() or (run and first != state):
            raise RuntimeError("nonfinite or divergent state on replay")
        first = state
    print(json.dumps(dict(mujoco=mujoco.__version__, time_s=data.time, qpos_qvel=state)))


if __name__ == "__main__":
    main()
