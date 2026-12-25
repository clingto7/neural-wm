"""Frame-zero m5.1 tabletop reconstruction. All distances in metres."""
import json
import os
from pathlib import Path

import numpy as np

import m32
import m51_table
from target_client import TargetClient, decode_camera


def _components(mask, depth):
    remaining = set(zip(*np.nonzero(mask)))
    while remaining:
        stack = [remaining.pop()]
        component = []
        while stack:
            i, j = stack.pop()
            component.append((i, j))
            for neighbor in ((i-1,j), (i+1,j), (i,j-1), (i,j+1)):
                if neighbor in remaining and abs(depth[neighbor] - depth[i,j]) < .08:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
        yield np.array(component).T


def _rectangles(mask):
    """Merge matching horizontal runs, preserving holes and disjoint intervals."""
    active = {}
    for i, row in enumerate(mask):
        ends = np.flatnonzero(np.diff(np.r_[False, row, False]))
        runs = set(map(tuple, ends.reshape(-1, 2)))
        for run in active.keys() - runs:
            yield active.pop(run), i, *run
        for run in runs:
            active.setdefault(run, i)
    for run, start in active.items():
        yield start, len(mask), *run


def _robot_rays(panda_path, q, eye, k):
    import mujoco as mj
    from panda import configure

    xml = """<mujoco><option/><worldbody><body name="tool"/><camera name="top"/>
             </worldbody></mujoco>"""
    model = mj.MjModel.from_xml_string(configure(xml, Path(panda_path)))
    data = mj.MjData(model)
    data.qpos[:] = q
    mj.mj_forward(model, data)

    def distance(i, j):
        ray = np.array([(j+.5-k[0,2])/k[0,0], (k[1,2]-i-.5)/k[1,1], -1.])
        return mj.mj_ray(model, data, eye, ray, None, True, -1, None)
    return distance


def estimate(observation, panda_path=None, *, mass=.25):
    camera, encoder = observation["top"], observation["encoder"]
    if any((observation["frame"], encoder["time_s"], camera["time_s"])):
        raise ValueError("registration: need synchronized frame zero")
    k = np.asarray(camera["K"])
    if k.shape != (3, 3) or not np.isfinite(k).all() or min(k.diagonal()) <= 0:
        raise ValueError("registration: invalid intrinsics")
    q = np.asarray(encoder["joint_rad"])
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("registration: invalid joints")
    pose = np.asarray(camera["world_T_camera"])
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[:3, :3], np.diag([1,-1,-1]), rtol=0, atol=1e-6)
            or not np.allclose(pose[3], [0,0,0,1])):
        raise ValueError("registration: need aligned ceiling camera")
    table = m51_table.estimate(observation)
    rgb, depth = decode_camera(camera)
    eye = np.asarray(camera["world_T_camera"])[:3, 3]
    height = eye[2] - depth - table["top_m"]
    # Reject table noise, then identify robot components by predicted optical depth.
    foreground = np.isfinite(height) & (depth > 0) & (height > .008)
    distance = _robot_rays(panda_path or os.environ["M4_PANDA"], q, eye, k)
    robot_pixels = 0
    candidates = []
    for rows, cols in _components(foreground, depth):
        if len(rows) < 12:
            continue
        stride = max(1, len(rows)//128)
        matches = [abs(distance(i, j) - depth[i,j]) < .02
                   for i, j in zip(rows[::stride], cols[::stride])]
        if np.mean(matches) > .5:
            robot_pixels += len(rows)
        else:
            candidates.append((rows, cols))
    if len(candidates) != 1:
        raise ValueError(f"segmentation: {len(candidates)} objects")
    rows, cols = candidates[0]
    h = float(np.median(height[rows, cols]))
    scale = (eye[2] - table["top_m"] - h) / k.diagonal()[:2]
    center = np.array([cols.mean(), rows.mean()]) + .5
    xy = eye[:2] + (center - k[:2, 2]) * scale * [1, -1]
    mask = np.zeros_like(foreground)
    mask[rows, cols] = True
    boxes = []
    for top, bottom, left, right in _rectangles(mask):
        x0, x1 = (np.array([left, right]) - center[0]) * scale[0]
        y0, y1 = (center[1] - np.array([bottom, top])) * scale[1]
        boxes.append([x0, y0, 0., x1, y1, h])
    world = dict(version="m31-rgbd-2", origin_m=[*xy, table["top_m"]], boxes_m=boxes,
                 table=table, joint_rad=encoder["joint_rad"], robot_pixels=robot_pixels,
                 encoder_time_s=encoder["time_s"],
                 object_pixels=len(rows), rgb=np.median(rgb[mask], axis=0).tolist())
    return m32.snapshot(world, m32.initialize(world, mass=mass, opened=m32.NAMES))


def export(saved, panda_path, out):
    """Write a portable m4_world.World directory including public robot meshes."""
    import shutil
    import xml.etree.ElementTree as ET

    import mujoco as mj
    import m4_world

    panda_path, out = Path(panda_path), Path(out)
    w = saved["world"]
    root = m4_world.scene(saved, panda_path)
    table = m51_table.table_geom(w["table"])
    root.find(".//geom[@name='table']").attrib.update(
        type="box", pos=m32.numbers(table["pos"]), size=m32.numbers(table["size"]))
    for geom in root.findall(".//body[@name='estimate']/geom"):
        geom.set("rgba", m32.numbers([*np.divide(w["rgb"], 255), 1]))
    out.mkdir()
    (out/"mesh").mkdir()
    files = ["snapshot.json", "world.xml"]
    for mesh in root.findall("asset/mesh"):
        name = "mesh/" + mesh.get("file")
        shutil.copyfile(panda_path.parent/name, out/name)
        files.append(name)
    (out/"snapshot.json").write_text(json.dumps(saved, allow_nan=False, sort_keys=True))
    ET.ElementTree(root).write(out/"world.xml", encoding="utf-8")
    model = mj.MjModel.from_xml_path(str(out/"world.xml"))
    d = mj.MjData(model)
    d.qpos[:7] = w["joint_rad"]
    mj.mj_forward(model, d)
    if any(c.dist < -1e-6 for c in d.contact):
        raise ValueError("registration: initial penetration")
    manifest = dict(version="m4-world-1", panda_sha256=m4_world.XML_HASH, mujoco=mj.__version__,
                    files={name: m4_world.digest(out/name) for name in files},
                    qpos=d.qpos.tolist(), qvel=d.qvel.tolist(), controller="M2 L0/L1",
                    timestep_s=model.opt.timestep)
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    return manifest


def probe(saved):
    """Public System 0 packets for a diagnostic sweep along world +y."""
    w = saved["world"]
    x, y, z = w["origin_m"]
    start = y + min(b[1] for b in w["boxes_m"]) - .05
    low = max(.029, z + .03)
    return [dict(op="trajectory", level="L1", points=[
        dict(frame=frame, target=[x, yy, zz, 0, 1, 0, 0])])
        for frame, yy, zz in ((1800, start, .19), (3600, start, low), (5400, y+.04, low))]


def replay(path, actions):
    """Submit each packet after draining its predecessor. Count direct contacts."""
    from m4_world import World

    world = World(path)
    m, d = world.model, world.data
    body = m.body("estimate").id
    tip, table = m.geom("tip").id, m.geom("table").id

    def run():
        world.reset()
        initial = d.qpos[7:10].copy()
        counts = {tip: 0, table: 0}
        for action in actions:
            world.system0.submit(action)
            while world.system0.pending:
                world.system0.tick(lambda *_: None)
                partners = {int(g) for c in d.contact for g, other in (c.geom, c.geom[::-1])
                            if m.geom_bodyid[other] == body}
                for geom in counts:
                    counts[geom] += int(geom in partners)
        if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
            raise ValueError("unstable replay")
        return dict(frame=world.system0.frame, tip_frames=counts[tip], table_frames=counts[table],
                    delta_m=(d.qpos[7:10]-initial).tolist(), qpos=d.qpos.tolist())

    first = run()
    if run() != first:
        raise ValueError("reset mismatch")
    return first


if __name__ == "__main__":
    import sys

    mode, directory, actions = sys.argv[1:]
    actions = Path(actions)
    try:
        if mode == "capture":
            client = TargetClient(sys.stdin, sys.stdout)
            if client.call("capabilities")["version"] != "m5.1":
                raise ValueError("expected m5.1")
            saved = estimate(client.call("sense"))
            export(saved, os.environ["M4_PANDA"], directory)
            with actions.open("x") as stream:
                json.dump(probe(saved), stream, allow_nan=False)
        elif mode == "replay":
            print(json.dumps(replay(directory, json.loads(actions.read_text())), allow_nan=False))
        else:
            raise ValueError("expected capture or replay")
    except (ValueError, KeyError, RuntimeError) as exc:
        print(json.dumps(dict(stage=mode, error=str(exc))), file=sys.stderr)
        sys.exit(1)
