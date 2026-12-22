"""Public calibrated top-camera supervision for M33 (#17)."""
import numpy as np

from target_client import decode_camera


def observation(world, frame):
    """Sample raw optical-axis metres and classify visibility in world coordinates."""
    if frame.get('depth_m') is None:
        depth = np.zeros(frame['rgb']['shape'][:2], dtype=np.float32)
    else:
        _, depth = decode_camera(frame)
    stride = max(1, int(np.ceil(max(depth.shape)/80)))
    v, u = np.mgrid[:depth.shape[0]:stride, :depth.shape[1]:stride]
    pose = np.asarray(frame['world_T_camera'])
    rays = np.stack((u,v,np.ones_like(u)), -1) @ np.linalg.inv(frame['K']).T @ pose[:3,:3].T
    eye = pose[:3,3]
    d = depth[::stride, ::stride]
    usable = np.isfinite(d) & (d > 0) & (rays[...,2] < -1e-8)
    d = np.where(usable, d, 0)
    height = eye[2] + rays[...,2]*d - world['origin_m'][2]
    # No support surface outside the tabletop. Far-plane returns can be
    # finite and positive, so depth positivity alone cannot detect them.
    usable &= height >= -.020
    d = np.where(usable, d, 0)
    occluded = usable & (height > max(b[5] for b in world['boxes_m'])+.012)
    valid = usable & ~occluded
    foreground = valid & (height > .008)
    counts = dict(valid=int(valid.sum()), foreground=int(foreground.sum()),
                  occluded=int(occluded.sum()), invalid=int((~usable).sum()))
    # Excluded rays still pass through tensor arithmetic; use a finite downward ray.
    rays = np.where(usable[...,None], rays, [0.,0.,-1.])
    return dict(ray=rays.reshape(-1,3), eye=eye, depth=d.ravel(),
                valid=valid.ravel(), foreground=foreground.ravel(), counts=counts)
