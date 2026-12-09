"""A primitive graph predicts contact impulses applied to the second endpoint."""
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn
from torch.nn import functional as F

from .physics import _inverse_properties

CHECKPOINT = Path(__file__).with_name("weights") / "movi-a-local.pt"


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def features(bodies, state, graph):
    """Discard isolated nodes. No output at this step depends on their embeddings."""
    nodes, index = np.unique(np.stack((graph.i, graph.j)), return_inverse=True)
    index = index.reshape(2, -1)
    owner = graph.owner[nodes]
    body_i, body_j = owner[index]
    rotations = Rotation.from_quat(state.quaternion).as_matrix()
    inverse_mass, inverse_inertia = _inverse_properties(bodies, rotations)
    props = np.array([[1 / b.mass, b.radius, b.friction, b.restitution, np.isinf(b.mass)]
                      for b in bodies])
    arm = graph.xyz[nodes] - state.position[owner]
    node_v = state.velocity[owner] + np.cross(state.omega[owner], arm)
    # The static plane is homogeneous under horizontal translations.
    arm[np.isinf([b.mass for b in bodies])[owner]] = 0
    node = np.column_stack((arm, node_v / 5, state.omega[owner] / 10, props[owner]))
    normal, rel = graph.normal, graph.rel_velocity
    vn = np.sum(normal * rel, axis=1, keepdims=True)
    tangent = rel - normal * vn
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
    basis = np.stack((normal, tangent, np.cross(normal, tangent)), axis=1)
    pairs = body_i * len(bodies) + body_j
    _, groups, counts = np.unique(pairs, return_inverse=True, return_counts=True)
    scale = 1 / ((inverse_mass[body_i] + inverse_mass[body_j]) * counts[groups])
    # Normal relative velocity change per unit normal impulse (inverse kg).
    effective_inverse_mass = inverse_mass[body_i] + inverse_mass[body_j]
    for ids in (body_i, body_j):
        angular_axis = np.cross(graph.point - state.position[ids], normal)
        effective_inverse_mass += np.einsum("ei,eij,ej->e", angular_axis,
                                            inverse_inertia[ids], angular_axis)
    edge = np.column_stack((normal, rel / 5, vn / 5, graph.gap / .15,
                            np.log1p(counts[groups]) / 5, np.log1p(effective_inverse_mass)))
    return (tensor(node), torch.from_numpy(index), tensor(edge), tensor(basis), tensor(scale))


def mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


class LocalImpulseGNN(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.encode = mlp(14, width, width)
        self.messages = nn.ModuleList(mlp(2 * width + 10, width, width) for _ in range(2))
        self.updates = nn.ModuleList(mlp(2 * width, width, width) for _ in range(2))
        self.decode = mlp(2 * width + 10, width, 3)
        nn.init.constant_(self.decode[-1].bias[0], -2)

    def forward(self, node, index, edge, basis, scale):
        h = self.encode(node)
        i, j = index
        degree = torch.bincount(index.flatten(), minlength=len(h)).clamp_min(1)[:, None]
        # Swapping endpoints flips both the contact normal and relative velocity.
        reversed_edge = torch.cat((-edge[:, :6], edge[:, 6:]), dim=1)
        for message, update in zip(self.messages, self.updates):
            to_i = message(torch.cat((h[i], h[j], edge), dim=1))
            to_j = message(torch.cat((h[j], h[i], reversed_edge), dim=1))
            aggregated = torch.zeros_like(h).index_add(0, i, to_i).index_add(0, j, to_j)
            h = h + update(torch.cat((h, aggregated / degree), dim=1))
        forward = self.decode(torch.cat((h[i], h[j], edge), dim=1))
        backward = self.decode(torch.cat((h[j], h[i], reversed_edge), dim=1))
        # n and tangent reverse together. Their cross product retains its sign,
        # so its scalar coefficient must be antisymmetric to reverse the impulse.
        parity = forward.new_tensor([1., 1., -1.])
        raw = .5 * (forward + backward * parity)
        normal = F.softplus(raw[:, :1]).clamp(max=15)
        coeff = torch.cat((normal, normal * torch.tanh(raw[:, 1:])), dim=1)
        return torch.einsum("ek,ekd->ed", coeff, basis) * scale[:, None]


def load_response(path=CHECKPOINT):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = LocalImpulseGNN(checkpoint["width"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    @torch.no_grad()
    def response(bodies, state, graph, dt):
        if not len(graph.i):
            return np.empty((0, 3))
        if not np.isclose(dt, checkpoint["dt"]):
            raise ValueError(f"checkpoint requires dt={checkpoint['dt']}")
        return model(*features(bodies, state, graph)).numpy().astype(float)

    return response
