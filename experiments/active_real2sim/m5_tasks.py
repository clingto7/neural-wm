"""Private paired sampler and public goal encodings."""

import mujoco as mj
import numpy as np

from m22_sensors import raw


def plan(rig, index, trial=1):
    """Same target across retries. Rotate stratified directions across cases."""
    seed = rig.seed
    rng = np.random.default_rng([seed, 127, index + 1])
    angle = np.random.default_rng([seed, 936]).uniform(-np.pi, np.pi) + index * np.pi / 2
    radius = np.max(np.linalg.norm(np.array(rig.shape.convex_hull.exterior.coords), axis=1))
    # Do not encode the exact object radius in the public region size.
    half = float(np.random.default_rng([seed, 222, index + 1]).uniform(0.115, 0.14))
    if radius > half:
        raise ValueError("object outside the supported footprint envelope")
    goal = np.r_[rng.uniform(-0.082, 0.082, 2), rng.uniform(-np.pi, np.pi)]
    rng = np.random.default_rng([seed, 171, index + 1, trial])
    if index < 0:
        return np.r_[rng.uniform(-0.06, 0.06, 2), rng.uniform(-np.pi, np.pi)], None, half, 0
    for rejects in range(128):
        a = angle + rng.uniform(-0.24, 0.24)
        if rejects > 32:
            a = rng.uniform(-np.pi, np.pi)
        xy = goal[:2] - rng.uniform(0.10, 0.18) * np.array([np.cos(a), np.sin(a)])
        if (
            np.max(abs(xy)) + radius < 0.29
            and np.all(abs(xy - rig.center) + radius < rig.half_size)
            and np.all(abs(goal[:2] - rig.center) + half < rig.half_size)
        ):
            return np.r_[xy, rng.uniform(-np.pi, np.pi)], goal.tolist(), half, rejects
    raise ValueError("no table-safe pair")


def place(d, pose):
    x, y, a = pose
    d.qpos[7:9] = [x, y]
    d.qpos[10:14] = [np.cos(a / 2), 0, 0, np.sin(a / 2)]


def brief(task, mode):
    pose = task == "pose"
    example = {"center_m": [0.05, -0.03]}
    if pose:
        example.update(delta_yaw_rad=0.4)
    else:
        example.update(half_width_m=0.12)
    return {
        "metric": "footprint IoU" if pose else "coverage",
        "threshold": 0.8 if pose else 0.95,
        "mode": mode,
        "frame": "world xy, footprint centroid; yaw relative to reset about +z"
        if pose
        else "world xy, axis-aligned square, any heading",
        "rule": "center in [-0.082,0.082] m per axis; uniform heading for pose; region half-width 0.115 to 0.14 m; table-safe starts",
        "example": example
        if mode == "numeric"
        else {
            "camera": "top",
            "rgb": "uint8 HWC",
            "schematic": [".....", "..XX.", "..X.."] if pose else ["GG..", "GG..", "...."],
            "legend": "X: desired object, G: shaded region",
        },
    }


def encode(rig, device, start, goal, half, task, mode):
    if mode == "numeric":
        result = {"center_m": goal[:2]}
        if task == "pose":
            result.update(delta_yaw_rad=float((goal[2] - start[2] + np.pi) % (2 * np.pi) - np.pi))
        else:
            result.update(half_width_m=half)
        return result
    # Render a separate reference, never teleport the live object or use a
    # semantic mask. Remove the robot from the reference image only.
    m = rig.model
    d = mj.MjData(m)
    place(d, goal)
    if task == "region":
        d.qpos[9] = -1.0
    mj.mj_forward(m, d)
    r = device.renderer
    r.update_scene(d, camera="ceiling")
    scene = r.scene
    for g in scene.geoms[: scene.ngeom]:
        if g.objtype == mj.mjtObj.mjOBJ_GEOM and m.geom_bodyid[g.objid] not in (
            0,
            m.body("object").id,
        ):
            g.rgba[3] = 0.0
    if task == "region":
        g = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            g,
            mj.mjtGeom.mjGEOM_BOX,
            np.array([half, half, 0.0001]),
            np.array([*goal[:2], rig.top + 0.0002]),
            np.eye(3).ravel(),
            np.array([0.3, 0.85, 0.7, 1.0], np.float32),
        )
        scene.ngeom += 1
    return {"camera": "top", "rgb": raw(r.render().copy())}
