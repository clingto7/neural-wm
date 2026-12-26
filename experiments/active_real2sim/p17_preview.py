"""Separate command-only forecasts from execution-conditioned replay."""
from pathlib import Path
import tempfile

import mujoco as mj
import numpy as np

from m4_world import World
from m51_scene import export


def preview(saved, start, commands, panda):
    """No sensor stream or recorded motion accepted beyond the frozen start."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)/"world"
        export(saved, panda, root)
        env = World(root)
        try:
            d, m = env.data, env.model
            d.qpos[:] = (*start.joints, *start.xyz_wxyz)
            d.qvel[:] = (*start.joint_velocity, *start.twist)
            d.time = start.tick*.001
            mj.mj_forward(m, d)
            servo = env.system0
            tip = m.geom("tip").id
            states, hits = [d.qpos.copy()], []
            for command in commands:
                servo.submit(command)
                while servo.pending:
                    tick = servo.frame
                    servo.tick(lambda *_: None)
                    if any(c.dist <= 0 and tip in c.geom for c in d.contact):
                        hits.append(tick + 1)  # PandaPlant refreshes contacts after integration.
                    states.append(d.qpos.copy())
            if any(w.number for w in d.warning) or not np.isfinite(states).all():
                raise RuntimeError("unstable command preview")
            return dict(start=start.pin, states=np.asarray(states).tolist(), hits=hits)
        finally:
            env.close()
