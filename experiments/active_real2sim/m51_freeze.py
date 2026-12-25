"""Pre-reveal m5.1 estimates. Keep the returned SHA-256 outside the bundle."""
import json
import os
from pathlib import Path
import platform
import shutil

import mujoco
import numpy

import m51_attributes
from m4_world import World, digest

VERSION = "m51-freeze-1"


def _inventory(root):
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("unexpected file type")
        if path.is_file() and path != root/"freeze.json":
            files[str(path.relative_to(root))] = digest(path)
    return files


def _validate(count, history, notes):
    if type(count) is not int or count < 1 or not isinstance(history, list) or not history:
        raise ValueError("need worlds and history")
    required = ("prior", "evidence", "uncertainty", "validation", "limitations", "revision")
    if not isinstance(notes, dict) or not all(notes.get(k) for k in required):
        raise ValueError("missing provenance")
    observed = False
    for event in history:
        op = event["request"]["op"]
        reply = event["reply"]
        if op not in ("capabilities", "sense", "trajectory") or "goal" in reply:
            raise ValueError("expected public exploration only")
        observed |= op == "sense" and "top" in reply and "encoder" in reply
    if not observed:
        raise ValueError("missing observation")


def freeze(root, snapshots, history, notes, *, panda_path=None, programs=()):
    """Seal ordered #67 snapshots and shared public request/reply records."""
    root = Path(root)
    _validate(len(snapshots), history, notes)
    panda = Path(panda_path or os.environ["M4_PANDA"])
    root.mkdir()
    source = root/"source"
    source.mkdir()
    modules = ("m51_attributes", "m51_params", "m51_fusion", "m51_freeze", "m51_scene", "m51_table", "m32", "m4_world", "panda",
               "protocol", "target_client", "m22_sensors", "m22_server", "m23_trajectory",
               "m5_control", "m21_server")
    for path in [*(Path(__file__).with_name(m+".py") for m in modules), *map(Path, programs)]:
        if (source/path.name).exists():
            raise ValueError("duplicate program")
        shutil.copyfile(path, source/path.name)
    for i, saved in enumerate(snapshots):
        m51_attributes.export_snapshot(saved, panda, root/str(i))
    shutil.copyfile(panda, root/"0/panda.xml")
    data = dict(files=_inventory(root), version=VERSION, count=len(snapshots), history=history, notes=notes,
                python=platform.python_version(), numpy=numpy.__version__, mujoco=mujoco.__version__)
    manifest = root/"freeze.json"
    manifest.write_text(json.dumps(data, sort_keys=True, allow_nan=False))
    return digest(manifest)


class Bundle:
    def __init__(self, root, data):
        self.root = root
        self.history = data["history"]
        self.notes = data["notes"]
        self.count = data["count"]

    def __len__(self):
        return self.count

    def _path(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(index)
        return self.root/str(index)

    def world(self, index=0, budget_s=60.):
        return World(self._path(index), budget_s)

    def export_cousin(self, out, index=0):
        """Materialize one hypothesis as an independent m4_world directory."""
        return shutil.copytree(self._path(index), out)


def load(root, sha256):
    root = Path(root)
    manifest = root/"freeze.json"
    if manifest.is_symlink() or not manifest.is_file() or digest(manifest) != sha256:
        raise ValueError("freeze digest mismatch")
    data = json.loads(manifest.read_text())
    if data["version"] != VERSION or data["mujoco"] != mujoco.__version__:
        raise ValueError("unsupported package or MuJoCo version")
    _validate(data["count"], data["history"], data["notes"])
    if _inventory(root) != data["files"]:
        raise ValueError("bundle contents mismatch")
    return Bundle(root, data)
