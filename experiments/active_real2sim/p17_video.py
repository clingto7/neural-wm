"""Public RGB-D evidence and a differentiable top-surface Gaussian projection."""
import jax
import jax.numpy as j
from mujoco.mjx._src.math import quat_to_mat
import numpy as np
from scipy.ndimage import uniform_filter

from p17_clock import sample_ms, world_points
from p17_window import surface, register
from target_client import decode_camera

CHANNELS = ("pose", "rgb", "mask", "depth", "flow")


def correspondence(a, b):
    """Sparse RGB patch flow. Ignore invalid, flat and inconsistent matches."""
    def match(source, dest):
        im = source.astype(float)/255
        patches = np.lib.stride_tricks.sliding_window_view(dest.astype(float)/255, (9, 9), axis=(0, 1))
        def lookup(y, x):
            if not (4 <= y < len(source)-4 and 4 <= x < source.shape[1]-4):
                return None
            patch = im[y-4:y+5, x-4:x+5].transpose(2, 0, 1)
            lo, left = max(0, y-16), max(0, x-16)
            costs = np.mean((patches[lo:y+9, left:x+9]-patch)**2, axis=(2,3,4))
            r, c = np.unravel_index(costs.argmin(), costs.shape)
            if costs[r, c] > .01:
                return None
            return np.array([r+lo+4, c+left+4])
        return lookup
    return match(a,b), match(b,a)


def evidence(world, video, start, horizon):
    frames = {sample_ms(r["top"]):r["top"] for r in video}
    origin = frames[start.tick]
    a, _ = decode_camera(origin)
    mask0, _, distance = surface(world, origin)
    edge = mask0 & (uniform_filter(mask0.astype(float), 5) < .9)
    xy0 = np.argwhere(edge)[::3]
    rows = []
    for t in range(start.tick+100, start.tick+horizon+1, 100):
        camera = frames[t]
        rgb, depth = decode_camera(camera)
        mask, visible, _ = surface(world, camera)
        (x, y, angle), _ = register(world, frames[0], camera)
        fwd, back = correspondence(a, rgb)
        matches = []
        for p in xy0:
            b = fwd(*p)
            if b is None or not mask[tuple(b)]:
                continue
            rev = back(*b)
            if rev is not None and np.linalg.norm(rev-p) <= 1.5:
                matches.append((p[::-1]+.5, b[::-1]+.5))
        if not matches:
            raise ValueError(f"no usable flow at {t}")
        uv, target = np.asarray(matches).transpose(1,0,2)
        xyz = world_points(origin, uv, np.full(len(uv), distance))
        q0 = np.array(start.xyz_wxyz)
        local = (xyz-q0[:3]) @ np.asarray(quat_to_mat(j.asarray(q0[3:])))
        def down(arr):
            return arr.reshape(40,4,40,4,-1).mean(axis=(1,3))
        base = camera["world_T_camera"][2][3]-world["origin_m"][2]
        rows.append((np.array([x,y,angle]), down(mask*1.), down(mask[...,None]*rgb/255),
                     down(np.where(mask, base-depth, 0)), down(visible*1.) >= .5, local, target))
    return rows


def loss_function(world, top, rows):
    # Equal-area quadrature at observed footprint pixels. Gaussian sigma in image pixels.
    mask, _, distance = surface(world, top)
    y, x = np.where(mask)
    xyz = world_points(top, np.c_[x+.5, y+.5], np.full(len(x), distance))
    local = j.asarray(xyz-world["origin_m"])
    k = j.asarray(top["K"])
    tr = j.asarray(top["world_T_camera"])
    colour = j.asarray(world["rgb"])/255
    pixels = j.asarray(np.indices((40,40))[::-1].reshape(2,-1).T*4+2)
    height = max(b[5] for b in world["boxes_m"])

    def frame(pose, row):
        ref, mask, rgb, depth, valid, points, flow = row
        rot = quat_to_mat(pose[3:]/j.linalg.norm(pose[3:]))
        def project(p):
            view = (p @ rot.T + pose[:3]-tr[:3,3]) @ tr[:3,:3]
            return (view @ k.T)[:,:2]/view[:,2:], view[:,2]
        uv, z = project(local)
        weights = j.exp(-j.sum((pixels[:,None]-uv[None])**2, axis=2)/(2*2.**2))
        density = weights.sum(axis=1)
        alpha = (1-j.exp(-density*.16)).reshape(40,40,1)
        dz = tr[2,3]-world["origin_m"][2]-(weights@z/(density+1e-12)).reshape(40,40,1)
        denom = j.sum(mask)+1e-8
        def mse(diff):
            return j.sum(valid*diff**2)/(denom*diff.shape[-1])
        yaw = j.arctan2(rot[1,0], rot[0,0])
        pose_loss = j.sum(((pose[:2]-ref[:2])/.04)**2)+2*(1-j.cos(yaw-ref[2]))
        return j.stack([pose_loss, mse(alpha*colour-rgb), mse(alpha-mask),
                        mse((alpha*dz-depth)/height), j.mean(((project(points)[0]-flow)/10)**2)])
    return lambda poses: j.stack([frame(p, r) for p,r in zip(poses, rows, strict=True)])
