"""Private paired sampler and public goal encodings."""
import numpy as np
import mujoco as mj
from m22_sensors import raw


def plan(rig, index, trial=1):
    """Same target across retries. Rotate stratified directions across cases."""
    seed = rig.seed
    rng = np.random.default_rng([seed, 127, index+1])
    angle = np.random.default_rng([seed, 936]).uniform(-np.pi,np.pi) + index*np.pi/2
    radius = np.max(np.linalg.norm(np.array(rig.shape.convex_hull.exterior.coords),axis=1))
    half = radius+.015
    goal = np.r_[rng.uniform(-.082,.082,2), rng.uniform(-np.pi,np.pi)]
    rng = np.random.default_rng([seed, 171, index+1, trial])
    if index < 0:
        return np.r_[rng.uniform(-.06,.06,2),rng.uniform(-np.pi,np.pi)], None, half, 0
    for rejects in range(128):
        a = angle + rng.uniform(-.24,.24)
        if rejects > 32:
            a = rng.uniform(-np.pi,np.pi)
        xy = goal[:2] - rng.uniform(.10,.18)*np.array([np.cos(a),np.sin(a)])
        if (np.max(abs(xy))+radius < .29 and
                np.all(abs(xy-rig.center)+radius < rig.half_size)
                and np.all(abs(goal[:2]-rig.center)+half < rig.half_size)):
            return np.r_[xy,rng.uniform(-np.pi,np.pi)], goal.tolist(), half, rejects
    raise ValueError("no table-safe pair")


def place(d, pose):
    x,y,a = pose
    d.qpos[7:9] = [x,y]
    d.qpos[10:14] = [np.cos(a/2),0,0,np.sin(a/2)]


def brief(task, mode):
    pose = task == "pose"
    example = dict(center_m=[.05,-.03])
    if pose:
        example.update(delta_yaw_rad=.4)
    else:
        example.update(half_width_m=.11)
    return dict(metric="footprint IoU" if pose else "coverage", threshold=.8 if pose else .95,
                mode=mode, frame="world xy, footprint centroid; yaw relative to reset about +z"
                if pose else "world xy, axis-aligned square, any heading",
                rule="center in [-0.082,0.082] m per axis; uniform heading for pose; table-safe starts",
                example=example if mode=="numeric" else dict(camera="top",rgb="uint8 HWC",
                    schematic=[".....","..XX.","..X.."] if pose else ["GG..","GG..","...."],
                    legend="X: desired object, G: shaded region"))


def encode(rig, device, start, goal, half, task, mode):
    if mode == "numeric":
        result = dict(center_m=goal[:2])
        if task == "pose":
            result.update(delta_yaw_rad=float((goal[2]-start[2]+np.pi)%(2*np.pi)-np.pi))
        else:
            result.update(half_width_m=half)
        return result
    # Render a separate reference, never teleport the live object or use a
    # semantic mask. Remove the robot from the reference image only.
    m = rig.model
    d = mj.MjData(m)
    place(d,goal)
    if task == "region":
        d.qpos[9] = -1.
    mj.mj_forward(m,d)
    r = device.renderer
    r.update_scene(d,camera="ceiling")
    scene = r.scene
    for g in scene.geoms[:scene.ngeom]:
        if g.objtype == mj.mjtObj.mjOBJ_GEOM and m.geom_bodyid[g.objid] not in (0,m.body("object").id):
            g.rgba[3] = 0.
    if task == "region":
        g = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_BOX,np.array([half,half,.0001]),
                        np.array([*goal[:2],rig.top+.0002]),np.eye(3).ravel(),
                        np.array([.3,.85,.7,1.],np.float32))
        scene.ngeom += 1
    return dict(camera="top",rgb=raw(r.render().copy()))
