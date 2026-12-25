"""Portable Panda estimate built exclusively from M32 state and known equipment."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from m22_sensors import Sensors
from m22_server import PandaDevice
from m23_trajectory import PandaPlant, Trajectories
from m32 import model_xml
from panda import configure, HOME, ik, XML_HASH


def scene(saved, panda_path):
    root = ET.fromstring(model_xml(saved))
    root.find("option").set("timestep", ".001")
    ET.SubElement(root, "default").append(ET.Element("geom", contype="0", conaffinity="0"))
    world = root.find("worldbody")
    world.remove(world.find("body[@name='replay_tool']"))
    # panda.configure replaces the old tool with a robot-mounted tip.
    ET.SubElement(world, "body", name="tool")
    ET.SubElement(world, "camera", name="top")
    ET.SubElement(world, "light", pos="0 0 1", dir="0 0 -1", directional="true")
    table = world.find("geom[@name='table']")
    table.set("rgba", ".3 .3 .3 1")
    for geom in world.find("body[@name='estimate']").findall("geom"):
        geom.set("rgba", ".9 .35 .1 1")
    for pair in root.findall("contact/pair"):
        if pair.get("geom1") == "tool":
            pair.set("geom1", "tip")
    root = ET.fromstring(configure(ET.tostring(root, encoding="unicode"), panda_path))
    root.find("compiler").set("meshdir", "mesh")
    hand = root.find(".//body[@name='panda_hand']")
    ET.SubElement(hand, "camera", name="wrist", pos="0 -.16 .01",
                  xyaxes="1 0 0 0 -1 0", fovy="57")
    ET.SubElement(root.find("worldbody"), "camera", name="ceiling", pos="0 0 .76", fovy="51")
    return root


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(saved, panda_path, out):
    """Export a new immutable baseline. Use a fresh directory per estimate."""
    panda_path, out = Path(panda_path), Path(out)
    root = scene(saved, panda_path)
    out.mkdir()
    (out/"mesh").mkdir()
    paths = ["snapshot.json", "world.xml"]
    for mesh in root.findall("asset/mesh"):
        name = "mesh/"+mesh.get("file")
        shutil.copyfile(panda_path.parent/name, out/name)
        paths.append(name)
    (out/"snapshot.json").write_text(json.dumps(saved, allow_nan=False, sort_keys=True))
    ET.ElementTree(root).write(out/"world.xml", encoding="utf-8")
    model = mj.MjModel.from_xml_path(str(out/"world.xml"))
    d = mj.MjData(model)
    d.qpos[:7] = ik(model, mj.MjData(model), HOME, [0., -.16, .19])
    manifest = dict(version="m4-world-1", panda_sha256=XML_HASH, mujoco=mj.__version__,
                    files={name:digest(out/name) for name in paths}, qpos=d.qpos.tolist(),
                    qvel=d.qvel.tolist(), controller="M2 L0/L1", timestep_s=model.opt.timestep)
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    return manifest


class World:
    """Developer-side estimator. No session, random goal, score or oracle assets."""
    def __init__(self, path, budget_s=60.):
        root = Path(path)
        manifest = json.loads((root/"manifest.json").read_text())
        if manifest["version"] != "m4-world-1":
            raise ValueError("unsupported world")
        for name, expected in manifest["files"].items():
            if digest(root/name) != expected:
                raise ValueError(f"asset mismatch: {name}")
        self.saved = json.loads((root/"snapshot.json").read_text())
        self.model = mj.MjModel.from_xml_path(str(root/"world.xml"))
        self.data = mj.MjData(self.model)
        self.initial = manifest
        self.plant = PandaPlant(self)
        self.control = Trajectories(self.plant, budget_s)
        self.sensors = None
        self._servo = None
        self.reset()

    def reset(self, xy_yaw=None, joints=None):
        d = self.data
        mj.mj_resetData(self.model, d)
        d.qpos[:] = self.initial["qpos"]
        d.qvel[:] = self.initial["qvel"]
        if xy_yaw is not None:
            x,y,a = xy_yaw
            d.qpos[7:9] = [x,y]
            d.qpos[10:14] = [np.cos(a/2), 0., 0., np.sin(a/2)]
        if joints is not None:
            if np.shape(joints) != (7,):
                raise ValueError("need seven joint positions")
            d.qpos[:7] = joints
        if not np.all(np.isfinite(d.qpos)):
            raise ValueError("invalid initial pose")
        mj.mj_forward(self.model, d)
        self.control.start_s = d.time
        if self._servo is not None:
            self._servo.reset()
        if self.sensors:
            self.sensors.reset_stream()

    @property
    def system0(self):
        """Use the same frame and replacement semantics as the M5 station."""
        if self._servo is None:
            from m5_control import Servo
            self._servo = Servo(self.control)
        return self._servo

    def encoders(self):
        return self.data.time, self.data.qpos[:7].copy()

    def execute(self, request, settle=False, record=None):
        if request.get("op") != "trajectory":
            raise ValueError("expected trajectory")
        reply = self.control.trajectory(request, self, record or (lambda *_: None), settle=settle)
        if any(w.number for w in self.data.warning):
            raise RuntimeError("simulation warning")
        return reply

    def observe(self):
        if self.sensors is None:
            self.sensors = Sensors(PandaDevice(self), "ideal")
        return self.sensors.snapshot()

    def close(self):
        if self.sensors is not None:
            self.sensors.device.renderer.close()
            self.sensors = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("panda", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(json.loads(args.snapshot.read_text()), args.panda, args.out)
