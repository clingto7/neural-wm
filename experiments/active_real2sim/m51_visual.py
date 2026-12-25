"""Object-local isotropic 3D Gaussians for M5.1 xyz + wxyz or xyz + yaw."""
import math

import torch


def build(world, pitch=.008):
    """Copy the estimated visible top surface. No collider references retained."""
    points = []
    for x, y, _, right, back, z in world.get("display_m", world["boxes_m"]):
        nx = math.ceil((right-x)/pitch)
        ny = math.ceil((back-y)/pitch)
        for i in range(nx):
            for j in range(ny):
                points.append([x+(i+.5)*(right-x)/nx, y+(j+.5)*(back-y)/ny, z])
    return dict(local=points, sigma=pitch*.65, color=[v/255 for v in world["rgb"]])


def render(cloud, pose, camera, shape, *, backend="torch"):
    """Absolute pose in m/rad. Return premultiplied RGB, expected optical m, alpha."""
    local = pose.new_tensor(cloud["local"])
    if pose.shape == (4,):
        angle = pose[3]/2
        q = torch.stack((angle.cos(), angle*0, angle*0, angle.sin()))
    elif pose.shape == (7,) and pose[3:].norm() > 0:
        q = pose[3:]/pose[3:].norm()
    else:
        raise ValueError("expected xyz + yaw or xyz + nonzero wxyz")
    axis = q[1:].expand_as(local)
    cross = 2*torch.linalg.cross(axis, local)
    means = pose[:3] + local + q[0]*cross + torch.linalg.cross(axis, cross)
    transform = pose.new_tensor(camera["world_T_camera"])
    view = (means-transform[:3, 3]) @ transform[:3, :3]
    k = pose.new_tensor(camera["K"])
    if backend == "torch":
        return _torch(view, k, cloud, shape)
    if backend != "gsplat" or not pose.is_cuda or pose.dtype != torch.float32:
        raise ValueError("select torch or use CUDA float32 for gsplat")
    from gsplat import rasterization

    n = len(view)
    quats = view.new_zeros((n, 4))
    quats[:, 0] = 1
    # Already in optical coordinates. Isotropic covariance is rotation invariant.
    image, alpha, _ = rasterization(
        view.contiguous(), quats, torch.full_like(view, cloud["sigma"]),
        view.new_full((n,), .95), view.new_tensor(cloud["color"]).repeat(n, 1),
        torch.eye(4, device=view.device, dtype=view.dtype)[None], k[None],
        shape[1], shape[0], packed=False, near_plane=.01, render_mode="RGB+ED")
    return image[0, ..., :3], image[0, ..., 3], alpha[0, ..., 0]


def _torch(view, k, cloud, shape):
    # Pinhole projection of sigma² I via the perspective Jacobian.
    view = view[view[:, 2] > .01]
    view = view[view[:, 2].argsort()]
    rows, cols = [torch.arange(n, device=view.device, dtype=view.dtype)+.5 for n in shape]
    yy, xx = torch.meshgrid(rows, cols, indexing="ij")
    pixels = torch.stack((xx, yy), -1)
    trans = torch.ones_like(xx)
    moment = torch.zeros_like(xx)
    eye = torch.eye(2, device=view.device, dtype=view.dtype)

    def composite(block, trans):
        depth = block[:, 2]
        uv = block[:, :2]/depth[:, None]
        delta = pixels - (uv*k.diag()[:2]+k[:2, 2])[:, None, None]
        scale = cloud["sigma"]*k.diag()[:2]/depth[:, None]
        cov = (eye + uv[:, :, None]*uv[:, None, :])*scale[:, :, None]*scale[:, None, :] + .3*eye
        radius2 = torch.einsum("nhwi,nij,nhwj->nhw", delta, cov.inverse(), delta)
        opacity = .95*torch.exp(-.5*radius2)
        cumulative = (1-opacity).cumprod(0)
        weight = torch.cat((trans[None], trans*cumulative[:-1]))*opacity
        return trans*cumulative[-1], (weight*depth[:, None, None]).sum(0)

    for block in view.split(32):
        if not len(block):
            break
        if view.requires_grad:
            from torch.utils.checkpoint import checkpoint
            trans, part = checkpoint(composite, block, trans, use_reentrant=False)
        else:
            trans, part = composite(block, trans)
        moment = moment + part
    alpha = 1-trans
    return alpha[..., None]*view.new_tensor(cloud["color"]), moment/alpha.clamp_min(1e-6), alpha


def gradient(cloud, pose, camera, target, *, occluder=None, backend="torch"):
    """Derivative of mean silhouette squared error at an absolute pose."""
    p = pose.detach().requires_grad_()
    _, depth, alpha = render(cloud, p, camera, target.shape, backend=backend)
    if not (alpha > .05).any():
        return "out_of_view", None
    valid = torch.ones_like(alpha, dtype=torch.bool)
    if occluder is not None:
        valid = ~((occluder > 0) & (occluder < depth))
        if not (valid & (alpha > .05)).any():
            return "occluded", None
    if not (valid & (target > .05)).any():
        return "no_foreground", None
    loss = (alpha-target.detach().to(alpha))[valid].square().mean()
    return "ok", torch.autograd.grad(loss, p)[0]
