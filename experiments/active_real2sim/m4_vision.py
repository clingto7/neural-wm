"""Instantaneous training camera adapter for a portable M4 estimated world."""
import mujoco as mj
import numpy as np

from m22_server import PandaDevice
from m22_sensors import raw


def composite(rgb, depth, camera_xyz, colors, K):
    """Truncated isotropic splats, front-to-back alpha with opaque scene depth."""
    h, w = depth.shape
    valid = camera_xyz[:, 2] > .04
    xyz, color = camera_xyz[valid], colors[valid]
    z = xyz[:, 2]
    uv = (xyz @ K.T)[:, :2]/z[:, None]
    sigma = .0026*K[0, 0]/z
    # Group by footprint to bound memory when only some points approach the wrist.
    parts = []
    sizes = np.ceil(3*sigma).astype(int)
    for radius in np.unique(sizes):
        ids = np.flatnonzero(sizes == radius)
        axis = np.arange(-radius, radius+1)
        offsets = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        xy = np.rint(uv[ids]).astype(int)[:, None, :] + offsets
        delta = (xy - uv[ids, None, :])/sigma[ids, None, None]
        sq = (delta**2).sum(axis=-1)
        x, y = xy[..., 0], xy[..., 1]
        i, j = np.nonzero((sq <= 9) & (x >= 0) & (x < w) & (y >= 0) & (y < h))
        parts.append((y[i,j]*w+x[i,j], ids[i], .85*np.exp(-.5*sq[i,j])))
    if not parts:
        return rgb.copy(), depth.copy()
    px, idx, alpha = (np.concatenate(part) for part in zip(*parts))
    visible = np.flatnonzero(z[idx] < depth.ravel()[px])
    if not visible.size:
        return rgb.copy(), depth.copy()
    order = visible[np.lexsort((z[idx[visible]], px[visible]))]
    px, idx, alpha = px[order], idx[order], alpha[order]
    # Exclusive sum of log transmittance, restarting at each new pixel.
    start = np.r_[True, px[1:] != px[:-1]]
    first = np.flatnonzero(start)
    prefix = np.r_[0., np.cumsum(np.log1p(-alpha))[:-1]]
    trans = np.exp(prefix - prefix[np.maximum.accumulate(np.where(start, np.arange(len(px)), 0))])
    weights = alpha*trans
    coverage = np.add.reduceat(weights, first)
    fg = np.add.reduceat(weights[:, None]*color[idx], first, axis=0)
    out = rgb.reshape(-1, 3).copy()
    unique = px[first]
    mix = fg + (1.-coverage[:, None])*out[unique]
    out[unique] = np.clip(np.rint(mix), 0, 255)
    # Median return avoids blending depths across the foreground discontinuity.
    median = (trans > .5) & (trans*(1-alpha) <= .5)
    result = depth.flatten()
    result[px[median]] = z[idx[median]]
    return out.reshape(rgb.shape), result.reshape(depth.shape)


def markers(scene, boxes, goal, task, height):
    x, y, yaw = goal
    if task == "region":
        boxes = np.array([[-.12, -.12, 0., .12, .12, .0002]])
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    for a,b,_,u,v,_ in boxes:
        pos = np.array([x, y, height+.0002]) + rotation @ [(a+u)/2, (b+v)/2, 0]
        if scene.ngeom >= scene.maxgeom:
            raise RuntimeError("exhausted scene capacity")
        mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_BOX,
                        np.array([(u-a)/2, (v-b)/2, .0001]), pos, rotation.ravel(),
                        np.array([.1,.8,.8,1.], dtype=np.float32))
        scene.ngeom += 1


class Vision:
    """One renderer per world. Randomization is stable for the episode."""
    def __init__(self, world, seed=0, randomize=False):
        self.world = world
        estimate = world.saved["world"]
        self.boxes = np.asarray(estimate["boxes_m"])
        self.cloud = np.asarray(estimate.get("splats", []))
        self.floor = estimate["origin_m"][2]
        self.device = PandaDevice(world)
        self.solids = {world.model.geom(f"solid_{i}").id for i in range(len(self.boxes))}
        self.randomize = randomize
        self.reset(seed)

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        self.gain = rng.uniform(.85, 1.15, 3) if self.randomize else np.ones(3)

    def capture(self, goal=None, mode="mixed", task="pose"):
        if mode not in ("mixed", "native") or task not in ("pose", "region"):
            raise ValueError("invalid render mode or task")
        if goal is not None and (np.shape(goal) != (3,) or not np.isfinite(goal).all()):
            raise ValueError("expected finite goal x, y, yaw")
        if mode == "mixed" and (self.cloud.ndim != 2 or self.cloud.shape[1] != 6
                                or not self.cloud.size or not np.isfinite(self.cloud).all()):
            raise ValueError("mixed rendering needs finite local XYZ/RGB splats")
        t, q = self.world.encoders()
        tcp, cameras = self.device.calibration(q)
        frame = dict(encoder=dict(time_s=t, joint_rad=q.tolist(), world_T_tcp=tcp.tolist()))
        d = self.device.fk
        d.qpos[:] = self.world.data.qpos
        mj.mj_forward(self.world.model, d)
        renderer = self.device.renderer
        for name, (K, pose) in cameras.items():
            renderer.update_scene(d, camera="ceiling" if name == "top" else name)
            scene = renderer.scene
            if mode == "mixed":
                for geom in scene.geoms[:scene.ngeom]:
                    if geom.objtype == mj.mjtObj.mjOBJ_GEOM and geom.objid in self.solids:
                        geom.pos[:] = [100., 100., 100.]  # per-frame render copy only
            if goal is not None:
                markers(scene, self.boxes, goal, task, self.floor)
            rgb = renderer.render().copy()
            renderer.enable_depth_rendering()
            try:
                depth = renderer.render().copy()
            finally:
                renderer.disable_depth_rendering()
            if mode == "mixed":
                body = d.body("estimate")
                xyz = self.cloud[:, :3] @ body.xmat.reshape(3,3).T + body.xpos
                camera_xyz = (xyz-pose[:3,3]) @ pose[:3,:3]
                before_rgb, before_depth = rgb, depth
                rgb, depth = composite(rgb, depth, camera_xyz, self.cloud[:,3:], K)
                # Compare with this exact no-object pass. Native MSAA and shadow
                # samples can differ where the solid proxy was removed.
                in_front = before_depth < camera_xyz[:,2].min()
                if (not np.array_equal(before_depth[in_front], depth[in_front]) or
                        not np.array_equal(before_rgb[in_front], rgb[in_front])):
                    raise RuntimeError("splat overwrote foreground")
            if self.randomize:
                rgb = np.clip(np.rint(rgb*self.gain), 0, 255).astype(np.uint8)
            frame[name] = dict(time_s=t, rgb=raw(rgb), depth_m=raw(depth),
                               K=K.tolist(), world_T_camera=pose.tolist())
        return frame

    def close(self):
        self.device.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
