"""M0.3. Calibrated overhead RGB only, known orange T and horizontal support."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import nvdiffrast.torch as dr

from protocol import load_episode, FRAMES, SIZE
from replay import Estimate
from geometry import MeshAsset, solid, surface


def register(episode, shape="T"):
    """Align the top face using RGB pixels, planar area centroid and silhouette."""
    g = shape if isinstance(shape,MeshAsset) else solid(shape)
    rgb = episode.rgb[0].astype(float)
    y, x = np.where(rgb[..., 0] - rgb[..., 2] > 65)
    if len(x) < 100:
        raise ValueError("object not visible")
    cam = episode.camera_to_world
    rays = np.column_stack((x+.5, y+.5, np.ones_like(x))) @ np.linalg.inv(episode.K).T
    rays = rays @ cam[:3, :3].T
    plane = cam[:3, 3] + rays * ((g.height-cam[2, 3]) / rays[:, 2:])
    center = plane[:, :2].mean(0)
    # Area-weighted geometric centroid (independent of the hidden mass distribution).
    if isinstance(g,MeshAsset):
        boxes = g.boxes
    else:
        boxes = np.array([[g.offset,(g.length-g.bar)/2,g.width/2,g.bar/2],
                          [0.,-g.bar/2,g.stem/2,(g.length-g.bar)/2]])
    centroid = np.average(boxes[:,:2],axis=0,weights=boxes[:,2]*boxes[:,3])
    best = None
    for degree in range(-180, 180):
        a = np.deg2rad(degree)
        c, s = np.cos(a), np.sin(a)
        R = np.array([[c, -s], [s, c]])
        local = (plane[:, :2] - center) @ R + centroid
        def outside(half, offset):
            d = np.abs(local - offset) - half
            return np.sum(np.maximum(d, 0.)**2, axis=1)
        cost = np.minimum.reduce([outside(row[2:],row[:2]) for row in boxes]).mean()
        if best is None or cost < best[0]:
            best = cost, np.r_[center - R @ centroid, g.height/2, np.cos(a/2), 0., 0., np.sin(a/2)]
    return best[1]


class TopFace:
    """Visible planar surface. Optical image origin at top left, pixel-edge K."""
    def __init__(self, episode, shape="T"):
        self.ctx = dr.RasterizeCudaContext()
        vertices, faces = surface(shape)
        self.faces = torch.tensor(faces, dtype=torch.int32, device="cuda")
        self.v = torch.tensor(vertices, device="cuda", dtype=torch.float32)
        self.P = torch.as_tensor(episode.K @ np.linalg.inv(episode.camera_to_world)[:3],
                                 device="cuda", dtype=torch.float32)

    def __call__(self, pose):
        xyz = self.v.expand(len(pose), -1, -1)
        w, r = pose[:, None, 3:4], pose[:, None, 4:].expand_as(xyz)
        cross = 2 * torch.cross(r, xyz, dim=-1)
        points = xyz + w * cross + torch.cross(r, cross, dim=-1) + pose[:, None, :3]
        x, y, z = (points @ self.P[:, :3].T + self.P[:, 3]).unbind(-1)
        clip = torch.stack((2*x/SIZE-z, 2*y/SIZE-z, z-.1, z), -1).contiguous()
        raster, _ = dr.rasterize(self.ctx, clip, self.faces, resolution=[SIZE, SIZE])
        alpha = (raster[..., 3:] > 0).float()
        return dr.antialias(alpha, raster, clip, self.faces)[..., 0]


def observed(rgb):
    # Color contrast suppresses the neutral table and blue pusher without labels.
    colors = torch.as_tensor(rgb, device="cuda", dtype=torch.float32)
    return ((colors[..., 0] - colors[..., 2]) / 125.).clamp(0, 1)


def objective(episode, sim, render):
    ref = observed(episode.rgb)
    def value(mu, grad=False):
        if grad:
            q, dq = sim.sensitivity(episode.motion, mu)
        else:
            _, q = sim.replay(episode.motion, mu)
        pose = torch.tensor(q[FRAMES], device="cuda", dtype=torch.float32, requires_grad=grad)
        diff = (render(pose) - ref)[:, None]
        loss = 100 * sum(F.avg_pool2d(diff, k).square().mean() for k in (1, 4, 16))
        if not grad:
            return loss.item()
        v, = torch.autograd.grad(loss, pose)
        gradient = np.tensordot(v.cpu().numpy(), dq[FRAMES], axes=2)
        return loss.item(), float(gradient) if gradient.ndim == 0 else gradient
    return value


def fit(episode, start, *, engine=None, pose0=None, render=None):
    if pose0 is None:
        pose0 = register(episode)
    sim = Estimate(pose0) if engine is None else engine.at_pose(pose0)
    if render is None:
        render = TopFace(episode)
    value = objective(episode, sim, render)
    mu = start
    initial = value(mu)
    trace = [[mu, initial]]
    for _ in range(10):
        loss, g = value(mu, True)
        if not np.isfinite(g):
            raise FloatingPointError("invalid RGB gradient")
        for step in (.08, .04, .02, .01, .005, .0025):
            candidate = float(np.clip(mu - np.sign(g)*step, .05, .65))
            trial = value(candidate)
            if trial < loss:
                mu = candidate
                trace.append([mu, trial])
                break
        else:
            break
    return dict(pose=pose0.tolist(), start=start, estimate=mu,
                initial_loss=initial, final_loss=value(mu), trace=trace)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clip", type=Path)
    args = p.parse_args()
    clip = load_episode(args.clip)
    for start in (.15, .45):
        print(json.dumps(fit(clip, start), allow_nan=False), flush=True)
