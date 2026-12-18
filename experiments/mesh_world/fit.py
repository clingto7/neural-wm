"""One-parameter mask calibration. No oracle poses or material labels in fit."""

from itertools import product

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

from world import ACTIONS, CAM, EYE, FPS, HALF, F, H, N, W

torch.set_num_threads(2)
CORNERS = np.array(list(product([-1, 1], repeat=3))) * HALF
Y, X = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")
GRID = torch.stack([X, Y], dim=-1).double()


def camera_space(q, vertices=CORNERS):
    v = q.new_tensor(vertices).expand(len(q), -1, -1)
    r = q[:, None, 4:].expand_as(v)
    t = 2 * torch.cross(r, v, dim=-1)
    xyz = v + q[:, None, 3:4] * t + torch.cross(r, t, dim=-1) + q[:, None, :3]
    return (xyz - q.new_tensor(EYE)) @ q.new_tensor(CAM.T)


def project(q, vertices=CORNERS):
    camera = camera_space(q, vertices)
    return F * camera[..., :2] / camera[..., 2:] + q.new_tensor([W / 2, H / 2])


def silhouette(uv):
    # Fixed visibility during each backward pass. Valid only for convex projections.
    masks = []
    for frame, points in zip(uv, uv.detach().numpy()):
        hull = frame[ConvexHull(points).vertices.copy()]
        edge = hull.roll(-1, 0) - hull
        normals = torch.stack([-edge[:, 1], edge[:, 0]], 1) / edge.norm(
            dim=1, keepdim=True
        )
        x, y = np.maximum(0, np.floor(points.min(0) - 7).astype(int))
        u, v = np.minimum([W, H], np.ceil(points.max(0) + 7).astype(int))
        if x >= u or y >= v:
            raise ValueError("object outside camera")
        dist = GRID[y:v, x:u] @ normals.T - (normals * hull).sum(1)
        alpha = torch.sigmoid(dist.amin(-1) / 0.55)
        masks.append(torch.nn.functional.pad(alpha, (x, W - u, y, H - v)))
    return torch.stack(masks)


def centers(mask):
    return torch.einsum("nhw,hwc->nc", mask, GRID) / mask.sum((1, 2))[:, None]


def analytic(mask, action, height=HALF[2]):
    uv = centers(mask).numpy()
    rays = np.column_stack(((uv - [W / 2, H / 2]) / F, np.ones(N))) @ CAM
    xyz = EYE + rays * ((height - EYE[2]) / rays[:, 2:3])
    speed = np.linalg.norm(action)
    x = (xyz[:7, :2] - xyz[0, :2]) @ (action / speed)
    t = np.arange(7) / FPS
    return float(
        np.clip(2 * (t * t) @ (speed * t - x) / (9.81 * np.sum(t**4)), 0.07, 0.5)
    )


def box_mask(q):
    return silhouette(project(q))


def objective(sim, mask, mode, render=box_mask):
    if mask.shape != (N, H, W) or not torch.all(mask.sum((1, 2)) > 0):
        raise ValueError("expected one nonempty mask per frame")
    obs = centers(mask)

    def evaluate(p):
        poses, jac = sim(float(p[0]), ACTIONS["train"], True)
        q = torch.tensor(poses, requires_grad=True)
        pred = render(q)
        c = ((centers(pred) - obs) ** 2).sum(1).mean() / 400
        i = (pred * mask).sum((1, 2))
        m = 1 - (i / (pred.sum((1, 2)) + mask.sum((1, 2)) - i)).mean()
        loss = {"center": c, "mask": m, "joint": c + m}[mode]
        grad = np.sum(torch.autograd.grad(loss, q)[0].numpy() * jac)
        if not np.isfinite(grad + loss.item()):
            raise FloatingPointError("invalid gradient")
        return loss.item(), np.array([grad])

    return evaluate


def fit(sim, mask, mode, start, render=box_mask):
    f = objective(sim, mask, mode, render)
    history = []

    def record(p):
        loss, g = f(p)
        history.append([float(p[0]), loss])
        return loss, g

    result = minimize(
        record,
        [start],
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.07, 0.5)],
        options={"maxiter": 20, "ftol": 1e-8},
    )
    return {
        "history": history,
        "mu": float(result.x[0]),
        "loss": f(result.x)[0],
        "converged": bool(result.success),
        "steps": result.nit,
        "status": str(result.message),
    }
