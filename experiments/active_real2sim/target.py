"""Native MuJoCo experiment harness. Only the returned Episode is agent data."""
import mujoco as mj
import numpy as np
from protocol import START, Episode, Motion, HZ, FPS, SIZE, STEPS, commands
from scene import model, initial, drive


class Target:
    def __init__(self, mu, *, com_shift=(0., 0.), shape="T"):
        self._model = model(mu, com_shift, shape=shape)
        self._renderer = mj.Renderer(self._model, height=SIZE, width=SIZE)
        self.reset()

    def close(self):
        self._renderer.close()

    def reset(self, start=START):
        self._data = initial(self._model, start)
        self._tick = 0

    def _frame(self):
        mj.mj_forward(self._model, self._data)
        self._renderer.update_scene(self._data, camera="top")
        return self._renderer.render().copy()

    def execute(self, action):
        episode, _, _ = self._record(action)
        return episode

    def _record(self, action):
        # Private evaluation trace never enters the public recording.
        m, d = self._model, self._data
        u = commands(d.qpos[:2], action)
        tick = self._tick + np.arange(STEPS + 1)
        xy, v, frames, pose = [], [], [], []
        penetration = 0.
        for i in range(STEPS + 1):
            if i % (HZ // FPS) == 0:
                frames.append(self._frame())
            xy.append(d.qpos[:2].copy())
            v.append(d.qvel[:2].copy())
            pose.append(d.qpos[2:].copy())
            if i < STEPS:
                d.qfrc_applied[:2] = drive(u[i], xy[-1], v[-1])
                mj.mj_step(m, d)
                if d.ncon:
                    penetration = max(penetration, -float(d.contact.dist.min()))
        self._tick += STEPS
        f = SIZE / (2 * np.tan(np.deg2rad(m.cam_fovy[0]) / 2))
        K = np.array([[f, 0, SIZE/2], [0, f, SIZE/2], [0, 0, 1]])
        c2w = np.eye(4)
        c2w[:3, :3] = d.cam_xmat[0].reshape(3, 3) @ np.diag([1, -1, -1])
        c2w[:3, 3] = d.cam_xpos[0]
        motion = Motion(tick, u, np.array(xy), np.array(v))
        return Episode(motion, np.stack(frames), K, c2w), np.stack(pose), penetration
