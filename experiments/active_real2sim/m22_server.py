"""M2.2 JSONL server and Panda sensor adapter."""
import argparse
import sys
from pathlib import Path

import numpy as np

from m21_server import serve
from m22_sensors import Sensors


def transform(position, rotation):
    result = np.eye(4)
    result[:3, 3] = position
    result[:3, :3] = rotation.reshape(3, 3)
    return result


class PandaDevice:
    def __init__(self, rig, size=160):
        import mujoco as mj
        self.rig = rig
        self.size = size
        self.fk = mj.MjData(rig.model)
        self.renderer = mj.Renderer(rig.model, width=size, height=size)

    def encoders(self):
        return self.rig.encoders()

    def calibration(self, measured):
        import mujoco as mj
        from m22_sensors import calibration
        m = self.rig.model
        self.fk.qpos[:7] = measured
        mj.mj_forward(m, self.fk)
        tcp = self.fk.site("tcp")
        cameras = {}
        for name, cam in (("top", "ceiling"), ("wrist", "wrist")):
            k, origin, rotation = calibration(m, self.fk, cam, self.size)
            cameras[name] = k, transform(origin, rotation.T)
        return transform(tcp.xpos, tcp.xmat), cameras

    def images(self, name):
        import mujoco as mj
        m, d = self.rig.model, self.rig.data
        # step2 has advanced qpos; refresh visual geometry in a separate data buffer.
        if not hasattr(self, "scene"):
            self.scene = mj.MjData(m)
        self.scene.qpos[:] = d.qpos
        mj.mj_forward(m, self.scene)
        self.renderer.update_scene(self.scene, camera="ceiling" if name == "top" else name)
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        try:
            depth = self.renderer.render().copy()
        finally:
            self.renderer.disable_depth_rendering()
        return rgb, depth


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panda", type=Path, required=True)
    parser.add_argument("--profile", choices=("ideal", "A", "B", "C"), default="B")
    parser.add_argument("--seed", type=int, default=22)
    return parser


if __name__ == "__main__":
    from m21_panda import PandaRig
    parser = arguments()
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    rig = PandaRig(args.panda)
    device = PandaDevice(rig)
    try:
        sensor = Sensors(device, args.profile, args.seed)
        with args.audit.open("x") as audit:
            serve(rig, sys.stdin, sys.stdout, audit, extensions=sensor.extensions())
    finally:
        device.renderer.close()
