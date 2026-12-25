"""Private M5 assets. Coordinates in metres, upright z, centered at footprint centroid."""

import hashlib
from itertools import product
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import shapely as sh
from shapely import affinity

from geometry import MeshAsset
from m21_panda import PandaRig
from panda import HOME, ik
from scene import model
from vip_scan import rig

CORNERS = np.array(list(product([-1.0, 1.0], repeat=3)))


def projected(asset, rotation=None):
    if rotation is None:
        rotation = np.eye(3)
    if len(asset.faces):
        xy = asset.vertices @ rotation[:2].T
        triangles = sh.polygons(xy[asset.faces])
        return sh.union_all(triangles[sh.area(triangles) > 1e-14], grid_size=1e-6)
    parts = []
    for x, y, w, h in asset.boxes:
        points = CORNERS * [w, h, asset.height / 2] + [x, y, 0.0]
        parts.append(sh.MultiPoint(points @ rotation[:2].T).convex_hull)
    return sh.union_all(parts)


def load_asset(seed, path=None, scale=1.0):
    rng = np.random.default_rng([seed, 730])
    if path is None:
        # Connected, uneven strips. The middle notch forces concavity.
        width = rng.uniform(0.015, 0.026)
        radii = rng.uniform(0.032, 0.068, 5)
        radii[2] = 0.018
        boxes = np.column_stack(
            (rng.uniform(-0.009, 0.009, 5), np.arange(-2, 3) * width, radii, np.full(5, width / 2))
        )
        asset = MeshAsset(np.empty((0, 3)), np.empty((0, 3), int), boxes, rng.uniform(0.03, 0.065))
        source = {"generator": "notched-1", "seed": seed}
    else:
        import trimesh

        mesh = trimesh.load(path, force="mesh", process=False, skip_materials=True)
        v = np.asarray(mesh.vertices) * scale
        f = np.asarray(mesh.faces)
        if (
            not len(f)
            or not np.isfinite(v).all()
            or not np.all(np.ptp(v, axis=0) > 0.005)
            or np.max(np.ptp(v, axis=0)) > 0.21
            or not 0 < scale < 1e4
        ):
            raise ValueError("need a finite, nondegenerate tabletop mesh in metres")
        v -= (v.min(0) + v.max(0)) / 2
        asset = MeshAsset(v, f, np.empty((0, 4)), float(np.ptp(v[:, 2])))
        source = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "scale": scale,
            "proxy": "12 horizontal strips, full height",
        }
    shape = projected(asset)
    if shape.is_empty or not shape.is_valid or shape.area < 1e-5:
        raise ValueError("invalid footprint")
    x, y = shape.centroid.coords[0]
    asset.vertices[:, :2] -= [x, y]
    asset.boxes[:, :2] -= [x, y]
    shape = affinity.translate(shape, -x, -y)
    if path is not None:
        a, b, c, d = shape.bounds
        dy = (d - b) / 12
        boxes = []
        for j in range(12):
            low = b + j * dy
            cut = shape.intersection(sh.box(a, low, c, low + dy))
            if cut.area > 1e-9:
                left, _, right, _ = cut.bounds
                boxes.append([(left + right) / 2, low + dy / 2, (right - left) / 2, dy / 2])
        asset.boxes = np.asarray(boxes)
    proxy = projected(MeshAsset([], [], asset.boxes, asset.height))
    source["projection_iou"] = shape.intersection(proxy).area / shape.union(proxy).area
    if source["projection_iou"] < 0.8:
        raise ValueError("poor collision approximation")
    return asset, shape, source


def score(shape, actual, xy, goal, task, half):
    moved = affinity.translate(actual, *xy)
    x, y, angle = goal
    if task == "region":
        target = sh.box(x - half, y - half, x + half, y + half)
        denom = moved.area
    else:
        target = affinity.translate(affinity.rotate(shape, angle, (0, 0), use_radians=True), x, y)
        denom = moved.union(target).area
    return moved.intersection(target).area / denom if denom else 0.0


def numbers(values):
    return " ".join(map(str, np.asarray(values).ravel()))


class Fixture(PandaRig):
    def __init__(self, args):
        seed = args.seed + (2**64 if args.split == "unseen" else 0)
        self.seed = seed
        self.asset, self.shape, self.source = load_asset(seed, args.mesh, args.scale)
        rng = np.random.default_rng([seed, 384])
        self.top = rng.uniform(-0.007, 0.007)
        self.half_size = rng.uniform(0.31, 0.38, 2)
        self.center = rng.uniform(-0.015, 0.015, 2)
        self.color = rng.uniform(0.16, 0.94, 3)
        self.friction = rng.uniform(0.22, 0.6)
        self.mass = rng.uniform(0.13, 0.41)

        def configure(xml):
            root = ET.fromstring(rig(xml, args.panda, (0.0, 0.0), False))
            table = root.find(".//geom[@name='table']")
            table.attrib.update(
                size=numbers([*self.half_size, 0.02]), pos=numbers([*self.center, self.top - 0.02])
            )
            body = root.find(".//body[@name='object']")
            body.remove(body.find("geom[@name='weight']"))
            body.set("pos", numbers([0, 0, self.top + self.asset.height / 2]))
            color = numbers([*self.color, 1])
            for g in body.findall("geom"):
                g.set("mass", str(float(g.get("mass")) * self.mass / 0.14))
                g.set("rgba", color if not len(self.asset.faces) else "0 0 0 0")
            if len(self.asset.faces):
                ET.SubElement(
                    root.find("asset"),
                    "mesh",
                    name="scan",
                    inertia="shell",
                    vertex=numbers(self.asset.vertices),
                    face=numbers(self.asset.faces),
                )
                ET.SubElement(
                    body,
                    "geom",
                    type="mesh",
                    mesh="scan",
                    rgba=color,
                    conaffinity="0",
                    contype="0",
                    mass="0",
                )
            if args.bullet:
                contact = root.find("contact")
                for pair in list(contact.findall("pair")):
                    if pair.get("geom1") in ("table", "tip"):
                        contact.remove(pair)
            return ET.tostring(root, encoding="unicode")

        self.model = model(self.friction, shape=self.asset, configure=configure)
        self.data = mj.MjData(self.model)
        self.rest = ik(self.model, mj.MjData(self.model), HOME, [0.0, -0.16, 0.19])
        self.data.qpos[:7] = self.rest
        mj.mj_forward(self.model, self.data)
