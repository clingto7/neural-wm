"""M33 RGB-D objective using visual.TopFace's CUDA rasterization and antialiasing."""
from functools import lru_cache

import numpy as np

from m33_depth import observation


@lru_cache(maxsize=1)
def _context(device):
    import nvdiffrast.torch as dr
    return dr.RasterizeCudaContext(device=device)


def _project(world, frames, transforms):
    """Project two triangles per reconstructed box into a padded sample grid."""
    import torch

    h, w = frames[0]['rgb']['shape'][:2]
    stride = (max(h, w)+79)//80
    shape = tuple((n+stride-1)//stride for n in (h, w))
    rows, cols = resolution = tuple((n+7)//8*8 for n in shape)
    projections = []
    for frame in frames:
        if tuple(frame['rgb']['shape'][:2]) != (h, w):
            raise ValueError('expected constant top camera resolution')
        projections.append(frame['K'] @ np.linalg.inv(frame['world_T_camera'])[:3])
    boxes = transforms.new_tensor(np.asarray(world['boxes_m']))
    corners = boxes[:, [0, 3, 3, 0], None]
    xy = torch.cat((corners, boxes[:, [1, 1, 4, 4], None]), -1).reshape(-1, 2)
    points = xy @ transforms[:, :2, :2].transpose(1, 2) + transforms[:, None, :2, 2]
    top = (boxes[:, 5]+world['origin_m'][2]).repeat_interleave(4)
    xyz = torch.cat((points, top[None, :, None].expand(len(frames), -1, 1)), -1)
    projection = transforms.new_tensor(np.stack(projections))
    x, y, z = (xyz @ projection[:, :, :3].transpose(1, 2) + projection[:, None, :, 3]).unbind(-1)
    # observation() samples u,v = 0,stride,... at raster centers 0.5,1.5,...
    vertices = torch.stack(((2*x/stride+z)/cols-z, (2*y/stride+z)/rows-z, z-.1, z), -1)
    faces = np.array([[0, 1, 2], [0, 2, 3]]) + 4*np.arange(len(boxes))[:, None, None]
    return vertices, faces.reshape(-1, 3), shape, resolution


def loss(world, clip, transforms, weights=(1., 625.)):
    """Return CPU double losses with autograd connected to absolute SE(2) poses."""
    import torch

    if np.shape(weights) != (2,) or not np.isfinite(weights).all() or min(weights) < 0:
        raise ValueError("expected two finite nonnegative loss weights")
    frames = clip['frames']
    if not frames or transforms.shape != (len(frames), 3, 3):
        raise ValueError('expected one transform per top frame')
    import nvdiffrast.torch as dr

    vertices, faces, (h, w), resolution = _project(world, frames, transforms)
    pos = vertices.to(device='cuda', dtype=torch.float32).contiguous()
    tri = torch.as_tensor(faces, dtype=torch.int32, device=pos.device)
    raster, _ = dr.rasterize(_context(pos.device), pos, tri, resolution=list(resolution))
    # Raster IDs are one-based, with two triangles per top and zero for the table.
    ids = raster[..., 3].long()
    heights = pos.new_tensor([0.] + [box[5] for box in world['boxes_m'] for _ in range(2)])
    image = torch.stack(((ids > 0).float(), heights[ids]), -1)
    smooth = dr.antialias(image, raster, pos, tri)
    mask, height = smooth[:, :h, :w].flatten(1, 2).to(transforms).unbind(-1)

    observations = [observation(world, frame) for frame in frames]
    def field(name):
        return transforms.new_tensor(np.stack([o[name] for o in observations]))

    valid, target = field('valid'), field('foreground')
    predicted = (world['origin_m'][2]+height-field('eye')[:, 2:3])/field('ray')[..., 2]
    silhouette = ((mask-target).square()*valid).sum() / (target*valid).sum().clamp_min(1)
    depth = ((predicted-field('depth')).square()*valid).sum() / valid.sum().clamp_min(1)
    parts = dict(mask=silhouette, depth_m2=depth, counts=[o['counts'] for o in observations])
    return weights[0]*silhouette + weights[1]*depth, transforms, parts
