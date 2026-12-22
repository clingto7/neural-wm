"""Server-owned simulated workstation for M2.1."""
import mujoco as mj
import numpy as np

from panda import HOME, ik
from scene import model
from vip_push import BLOCK
from vip_scan import rig


class PandaRig:
    def __init__(self, path):
        self.model = model(.3, shape=BLOCK, configure=lambda xml: rig(xml, path, "bottom", False))
        self.data = mj.MjData(self.model)
        self.rest = ik(self.model, mj.MjData(self.model), HOME, [0., -.16, .19])
        self.data.qpos[:7] = self.rest
        mj.mj_forward(self.model, self.data)

    def encoders(self):
        return self.data.time, self.data.qpos[:7].copy()

    def jog(self, delta, record):
        target = self.rest.copy()
        target[0] += np.clip(self.data.qpos[0] + delta - self.rest[0], -.02, .02)
        for _ in range(100):
            mj.mj_step1(self.model, self.data)
            command = np.clip(35 * (target - self.data.qpos[:7]), -.15, .15)
            self.data.ctrl[:] = command
            self.data.qfrc_applied[:7] = self.data.qfrc_bias[:7]
            mj.mj_step2(self.model, self.data)
            record(self.data.time, command.tolist(), self.data.qpos[:7].tolist())
