"""Public measured-motion replay and top-view silhouette supervision."""
import json

import numpy as np

from target_client import decode_camera


def load_clip(path, max_frames=16):
    """Read one sense/trajectory/trajectory/sense sweep, merging repeated sense packets."""
    enc, video = {}, {}
    if max_frames < 2:
        raise ValueError("need at least two video frames")
    with path.open() as stream:
        count = 0
        for count, raw in enumerate(stream, 1):
            reply = json.loads(raw)
            if count in (1, 4):
                packets = {k: [reply[k]] for k in ('encoder', 'top')}
            elif count in (2, 3):
                packets = reply['samples']
            else:
                raise ValueError("expected exactly one sweep")
            for p in packets['encoder']:
                enc[p['time_s']] = np.asarray(p['world_T_tcp'])[:3, 3]
            for p in packets['top']:
                video[p['time_s']] = p
    if count != 4 or len(enc) < 2 or len(video) < 2:
        raise ValueError("incomplete sweep")
    clock = np.array(sorted(enc))
    if not np.allclose(np.diff(clock), .01, atol=1e-5):
        raise ValueError("expected 100 Hz measured FK")
    ids = np.linspace(0, len(video)-1, min(len(video), max_frames)).round().astype(int)
    times = np.array(sorted(video))[ids]
    indices = np.rint((times-clock[0])/.01).astype(int)
    if np.any(indices < 0) or np.any(indices >= len(clock)) or np.max(abs(clock[indices]-times)) > .005001:
        raise ValueError("unmatched acquisition time")
    return dict(tcp=np.stack([enc[t] for t in clock]), indices=indices, frame_ids=ids,
                times=times, frames=[video[t] for t in times])


def rotation(angle):
    import torch
    c, s = angle.cos(), angle.sin()
    return torch.stack((c, -s, s, c), -1).reshape(*angle.shape, 2, 2)


def clip_loss(world, clip, values, *, weights=None, pixels=False, solver="legacy", renderer="soft"):
    """Return scalar loss and frame-aligned local-to-world SE(2) matrices (float64 CPU)."""
    import torch
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float64)
    boxes, origin, tcp = map(tensor, (world['boxes_m'], world['origin_m'], clip['tcp']))
    center = (boxes[:, :2]+boxes[:, 3:5])/2
    half = boxes[:, 3:5]-center
    if solver == 'impulse':
        from inertial import rollout
        poses = rollout(boxes, origin, tcp, values)
    elif solver == 'legacy':
        poses = _legacy(boxes, origin, tcp, values, center, half, tensor)
    else:
        raise ValueError('unknown solver')
    positions, angles = zip(*(poses[i] for i in clip['indices']))
    rotations = rotation(torch.stack(angles))
    positions = torch.stack(positions)
    upper = torch.cat((rotations, positions[..., None]), dim=-1)
    transforms = torch.cat((upper, tensor([0,0,1]).expand(len(upper),1,3)), dim=1)

    if renderer in ("splat","splat_l1") and weights is not None and not pixels:
        from splat_loss import loss as splat
        return splat(world, clip, transforms, weights, rgb_only=renderer=="splat_l1")
    if renderer == "raster" and weights is not None and not pixels:
        from raster_loss import loss as raster
        return raster(world, clip, transforms, weights)
    if renderer != "soft":
        raise ValueError("expected soft or weighted raster renderer")
    # Inverse projection onto each horizontal top face. Pixels share the same
    # rays for target extraction and rasterization, including camera tilt.
    rays, eyes, targets, visibility = [], [], [], []
    observations = []
    if weights is not None:
        from m33_depth import observation
        if np.shape(weights) != (2,) or not np.isfinite(weights).all() or min(weights) < 0:
            raise ValueError("expected two finite nonnegative loss weights")
    for frame in clip['frames']:
        if weights is not None:
            obs = observation(world, frame)
            observations.append(obs)
            eyes.append(obs['eye'])
            rays.append(obs['ray'])
            targets.append(obs['foreground'])
            visibility.append(obs['valid'])
            continue
        _, depth = decode_camera(frame)
        stride = max(1, int(np.ceil(max(depth.shape)/80)))
        v,u = np.mgrid[:depth.shape[0]:stride,:depth.shape[1]:stride]
        pose = np.asarray(frame['world_T_camera'])
        ray = np.stack((u,v,np.ones_like(u)), -1) @ np.linalg.inv(frame['K']).T @ pose[:3,:3].T
        eye = pose[:3,3]
        d = depth[::stride,::stride]
        height = eye[2]+ray[...,2]*d-world['origin_m'][2]
        valid = (d>0) & np.isfinite(d) & (height <= float(boxes[:,5].max())+.012)
        targets.append((height>.008).ravel())
        visibility.append(valid.ravel())
        eyes.append(eye)
        rays.append(ray.reshape(-1,3))
    ray, eye = tensor(np.stack(rays)), tensor(np.stack(eyes))
    top = origin[2]+boxes[:,5]
    t = (top[None,:,None]-eye[:,None,None,2])/ray[:,None,:,2]
    plane = eye[:,None,None,:2]+ray[:,None,:,:2]*t[...,None]
    local = torch.einsum('fbpi,fij->fbpj', plane-positions[:,None,None,:], rotations)
    edge = half[:,None,:]-(local-center[:,None,:]).abs()
    opacity = torch.sigmoid(edge.amin(-1)/.002)
    mask = opacity.amax(1)
    target, valid = tensor(np.stack(targets)), tensor(np.stack(visibility))
    loss = ((mask-target).square()*valid).sum() / (target*valid).sum().clamp_min(1)
    if weights is None:
        return loss, transforms
    height = (opacity*boxes[None,:,5,None]).amax(1)
    predicted = (origin[2]+height-eye[:,None,2])/ray[:,:,2]
    measured = tensor(np.stack([o['depth'] for o in observations]))
    depth_loss = ((predicted-measured).square()*valid).sum()/valid.sum().clamp_min(1)
    if pixels:
        return mask, predicted, target, measured, valid
    return (weights[0]*loss + weights[1]*depth_loss, transforms,
            dict(mask=loss, depth_m2=depth_loss, counts=[o['counts'] for o in observations]))


def _legacy(boxes, origin, tcp, values, center, half, tensor):
    import torch
    com = torch.stack([tensor(values[k]) for k in ('com_x', 'com_y')])
    mobility = 1/(1+tensor(values['table_friction']))
    mu = tensor(values['tool_friction'])
    grip = mu/(1+mu)
    radius2 = ((boxes[:, 3:5].amax(0)-boxes[:, :2].amin(0))**2).sum()/12
    xy, yaw = origin[:2], tensor(0.)
    poses = [(xy, yaw)]
    for p, delta in zip(tcp[:-1], tcp.diff(dim=0)):
        rot = rotation(yaw)
        offset = (p[:2]-xy) @ rot - center
        outside = offset.abs()-half
        distance = outside.clamp_min(0).norm(dim=1) + outside.amax(1).clamp_max(0)
        z = p[2]-origin[2]
        gap = torch.maximum(boxes[:, 2]-z, z-boxes[:, 5])-.024
        # Nearest eligible box of the compound, evaluated at this tick only.
        idx = torch.maximum(distance-.012, gap).argmin()
        contact = torch.sigmoid((.012-distance[idx])/.002)*torch.sigmoid(-gap[idx]/.002)
        normal = -offset[idx].sign()*torch.softmax(outside[idx]/.002, dim=0)
        normal = normal/normal.norm().clamp_min(1e-8)
        local = delta[:2] @ rot
        approach = (normal @ local).clamp_min(0)
        tangent = local-normal*(normal @ local)
        drive = mobility*contact*(normal*approach + grip*tangent)
        arm = (p[:2]-xy) @ rot - com
        turn = (arm[0]*drive[1]-arm[1]*drive[0])/(radius2+arm.square().sum())
        # Advance CoM, then recover the rotating geometry origin.
        xy = xy + rot @ (com+drive) - rotation(yaw+turn) @ com
        yaw = yaw+turn
        poses.append((xy, yaw))
    return poses
