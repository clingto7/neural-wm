"""M3.2 estimated-body physical parameter protocol (SI)."""
from copy import deepcopy
import math
import xml.etree.ElementTree as ET

import numpy as np

COM = ("com_x", "com_y", "com_z")
INERTIA = ("Ixx", "Iyy", "Izz", "Ixy", "Ixz", "Iyz")
CONTACT = ("table_friction", "table_restitution", "tool_friction", "tool_restitution")
NAMES = ("mass", *COM, *INERTIA, *CONTACT)


def initialize(world, *, mass, opened, values=None, bounds=None):
    """Uniform-density start from disjoint reconstructed boxes; explicit overrides allowed."""
    boxes = np.asarray(world["boxes_m"], dtype=float)
    if boxes.ndim != 2 or boxes.shape[1] != 6 or not len(boxes):
        raise ValueError("expected local M31 box bounds")
    size = boxes[:, 3:] - boxes[:, :3]
    if not np.all(np.isfinite(boxes)) or np.any(size <= 0):
        raise ValueError("invalid box bounds")
    centers = boxes[:, :3] + size/2
    volumes = size.prod(axis=1)
    weights = volumes / volumes.sum()
    com = weights @ centers
    tensor = np.zeros((3, 3))
    for w, s, r in zip(weights, size, centers-com):
        tensor += mass*w*(np.diag(((s@s)-s*s)/12 + r@r) - np.outer(r, r))
    components = tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    initial = dict(zip(NAMES, map(float, [mass, *com, *components, .5, 0, .5, 0])))
    initial.update(values or {})
    limits = {n: [-1e6, 1e6] for n in NAMES}
    for n in ("mass", *INERTIA[:3]):
        limits[n] = [1e-14, 1e6]
    for n in CONTACT:
        limits[n] = [0, 1 if n.endswith("restitution") else 10]
    limits.update(bounds or {})
    belief = dict(values=initial, bounds=limits, opened=list(opened))
    return validate(belief)


def update(belief, changes):
    if set(changes) - set(belief["opened"]):
        raise ValueError("parameter is frozen or unknown")
    return validate(dict(belief, values={**belief["values"], **changes}))


def validate(belief):
    values, bounds, opened = (belief[k] for k in ("values", "bounds", "opened"))
    if set(values) != set(NAMES) or set(bounds) != set(NAMES):
        raise ValueError("expected fourteen named values and ranges")
    if set(opened) - set(NAMES) or len(set(opened)) != len(opened):
        raise ValueError("unknown or repeated open parameter")
    for n in NAMES:
        lo, hi = bounds[n]
        if not np.all(np.isfinite([lo, hi, values[n]])) or not lo <= values[n] <= hi:
            raise ValueError(f"{n}: invalid range or value")
        if n in ("mass", *INERTIA[:3]) and lo <= 0:
            raise ValueError(f"{n}: positive range required")
        if n in CONTACT and (lo < 0 or (n.endswith("restitution") and hi > 1)):
            raise ValueError(f"{n}: invalid contact range")
    x, y, z, xy, xz, yz = (values[n] for n in INERTIA)
    a, b, c = np.linalg.eigvalsh([[x, xy, xz], [xy, y, yz], [xz, yz, z]])
    if a <= 0 or c > (a+b)*(1+1e-14):
        raise ValueError("unrealizable centroidal inertia")
    return belief


def snapshot(world, belief):
    """Standalone replay input. Frame zero starts at rest at the M31 body origin."""
    if world["version"] != "m31-rgbd-2":
        raise ValueError("unsupported world version")
    return deepcopy(dict(version="m32-1", world=world, belief=validate(belief)))


def numbers(values):
    return " ".join(repr(float(v)).removesuffix(".0") for v in values)


def model_xml(saved):
    if saved["version"] != "m32-1":
        raise ValueError("unsupported snapshot")
    w = saved["world"]
    v = validate(saved["belief"])["values"]
    origin = w["origin_m"]
    model = ET.Element("mujoco", model="m32")
    ET.SubElement(model, "option", timestep=".002", gravity="0 0 -9.81")
    world = ET.SubElement(model, "worldbody")
    ET.SubElement(world, "geom", name="table", type="plane", size="1 1 .01",
                  pos=numbers([0, 0, origin[2]]))
    body = ET.SubElement(world, "body", name="estimate", pos=numbers(origin))
    ET.SubElement(body, "freejoint")
    ET.SubElement(body, "inertial", mass=numbers([v["mass"]]),
                  pos=numbers(v[n] for n in COM), fullinertia=numbers(v[n] for n in INERTIA))
    # Park the replay tool clear of the reconstructed extent at frame zero.
    boxes = np.asarray(w["boxes_m"])
    park = np.asarray(origin) + boxes[:, 3:].max(axis=0) + .05
    tool = ET.SubElement(world, "body", name="replay_tool", mocap="true", pos=numbers(park))
    ET.SubElement(tool, "geom", name="tool", type="capsule", size=".012 .012",
                  contype="0", conaffinity="0")
    contact = ET.SubElement(model, "contact")
    for i, box in enumerate(boxes):
        lo, hi = box.reshape(2, 3)
        name = f"solid_{i}"
        ET.SubElement(body, "geom", name=name, type="box", pos=numbers((lo+hi)/2),
                      size=numbers((hi-lo)/2), contype="0", conaffinity="0")
        for partner in ("table", "tool"):
            mu = v[f"{partner}_friction"]
            e = v[f"{partner}_restitution"]
            log_e = math.log(e) if e else 0
            damping_ratio = -log_e/math.hypot(math.pi, log_e) if e else 1.
            ET.SubElement(contact, "pair", geom1=partner, geom2=name, condim="3",
                          friction=numbers([mu, mu, 0, 0, 0]),
                          solref=numbers([-2500, -100*damping_ratio]))
    return ET.tostring(model, encoding="unicode")
