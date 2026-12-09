"""Sparse rigid-body rollout in SI units. Quaternions use SciPy's xyzw order."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


@dataclass
class State:
    position: np.ndarray
    quaternion: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray


@dataclass
class Body:
    local: np.ndarray  # primitive centers in COM frame, meters
    radius: float  # finite envelope = 3 sigma for isotropic Gaussian nodes
    mass: float
    inertia: np.ndarray  # local COM inertia, kg m²
    friction: float = 0.5
    restitution: float = 0.0
    plane: bool = False  # surface samples share local +z normal

    @cached_property
    def tree(self):
        return cKDTree(self.local)


def mesh_body(vertices, faces, mass, inertia, count=96, friction=.5,
              restitution=0., radius=None, seed=0):
    """Include mesh extrema, then area-weighted triangle samples in COM coordinates."""
    vertices = np.asarray(vertices, dtype=float)
    triangles = vertices[np.asarray(faces, dtype=int)]
    a, b, c = triangles.transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if count < 1 or area.sum() <= 0:
        raise ValueError("mesh requires positive area and a positive sample count")
    corners = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
    extreme = np.unique(np.argmax(np.einsum("ni,ki->nk", vertices, corners), axis=0))[:count]
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(area), count - len(extreme), p=area / area.sum())
    u, v = rng.random((2, len(ids), 1))
    u = np.sqrt(u)
    centers = (1 - u) * a[ids] + u * ((1 - v) * b[ids] + v * c[ids])
    return Body(np.concatenate((vertices[extreme], centers)),
                .075 if radius is None else radius, mass, np.asarray(inertia),
                friction, restitution)


def table_body(half_extent=4., spacing=.12, friction=.3, restitution=.5, radius=None):
    """Square finite support at local z=0. Rows and columns include the origin."""
    limit = int(np.ceil(half_extent / spacing))
    xs, ys = np.meshgrid(np.arange(-limit, limit + 1) * spacing,
                         np.arange(-limit, limit + 1) * spacing)
    local = np.column_stack((xs.ravel(), ys.ravel(), np.zeros(xs.size)))
    return Body(local, spacing / np.sqrt(2) if radius is None else radius,
                np.inf, np.eye(3), friction, restitution, plane=True)


@dataclass
class Graph:
    xyz: np.ndarray
    owner: np.ndarray
    i: np.ndarray
    j: np.ndarray
    point: np.ndarray
    normal: np.ndarray
    gap: np.ndarray
    rel_velocity: np.ndarray
    gravity: np.ndarray


def graph(bodies, state, margin=.03, gravity=(0., 0., -9.81)):
    rotation = Rotation.from_quat(state.quaternion).as_matrix()
    world = [np.einsum("ni,ji->nj", body.local, r) + p for body, r, p in zip(bodies, rotation, state.position)]
    xyz = np.concatenate(world)
    sizes = [len(nodes) for nodes in world]
    offsets = np.cumsum([0] + sizes)
    owner = np.repeat(np.arange(len(bodies)), sizes)
    src, dst = [], []
    for a, body in enumerate(bodies):
        for b in range(a + 1, len(bodies)):
            other = bodies[b]
            if np.isinf(body.mass) and np.isinf(other.mass):
                continue
            # Query in the larger cloud's local frame to reuse its static kd-tree.
            s, t = (a, b) if sizes[a] <= sizes[b] else (b, a)
            query = np.einsum("ni,ij->nj", world[s] - state.position[t], rotation[t])
            cutoff = body.radius + other.radius + margin
            groups = bodies[t].tree.query_ball_point(query, cutoff, return_sorted=True)
            counts = np.fromiter(map(len, groups), dtype=int, count=len(query))
            if counts.any():
                left = np.repeat(np.arange(len(query)), counts) + offsets[s]
                right = np.concatenate([g for g in groups if len(g)]) + offsets[t]
                src.append(left if s == a else right)
                dst.append(right if s == a else left)
    i = np.concatenate(src) if src else np.empty(0, dtype=int)
    j = np.concatenate(dst) if dst else np.empty(0, dtype=int)
    a, b = owner[i], owner[j]
    delta = xyz[j] - xyz[i]
    distance = np.linalg.norm(delta, axis=1)
    normal = delta / np.maximum(distance[:, None], 1e-12)
    coincident = distance <= 1e-12
    if coincident.any():
        d = state.position[b[coincident]] - state.position[a[coincident]]
        lens = np.linalg.norm(d, axis=1)
        normal[coincident] = np.where(lens[:, None] > 1e-12,
                                      d / np.maximum(lens[:, None], 1e-12), [1., 0., 0.])
    radii = np.array([body.radius for body in bodies])
    gap = distance - radii[a] - radii[b]
    point = (xyz[i] + xyz[j] + (radii[a] - radii[b])[:, None] * normal) * .5
    for idx, body in enumerate(bodies):
        if body.plane:
            mask = (a == idx) | (b == idx)
            n = rotation[idx, :, 2]
            mobile = np.where((a[mask] == idx)[:, None], xyz[j[mask]], xyz[i[mask]])
            gap[mask] = np.einsum("ni,i->n", mobile - state.position[idx], n)
            point[mask] = mobile - .5 * gap[mask, None] * n
            normal[mask] = np.where((a[mask] == idx)[:, None], n, -n)
    va = state.velocity[a] + np.cross(state.omega[a], point - state.position[a])
    vb = state.velocity[b] + np.cross(state.omega[b], point - state.position[b])
    return Graph(xyz, owner, i, j, point, normal, gap, vb - va, np.asarray(gravity))


def _inverse_properties(bodies, rotation):
    inv_mass = np.array([1. / body.mass for body in bodies])
    inv_tensor = np.array([np.linalg.inv(body.inertia) if np.isfinite(body.mass)
                           else np.zeros((3, 3)) for body in bodies])
    return inv_mass, rotation @ inv_tensor @ rotation.transpose(0, 2, 1)


def _manifold(g, ids):
    """Deepest sample and up to three spatially separated samples per body pair."""
    first = ids[np.argmin(g.gap[ids])]
    chosen = [first]
    separation = np.full(len(ids), np.inf)
    for _ in range(min(3, len(ids) - 1)):
        d = g.point[ids] - g.point[chosen[-1]]
        separation = np.minimum(separation, np.sum(d * d, axis=1))
        k = np.argmax(separation)
        if separation[k] <= 1e-10:
            break
        chosen.append(ids[k])
    return chosen


def _skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def analytical(bodies, state, g, dt):
    """Projected Gauss-Seidel impulses with Coulomb friction and speculative contacts."""
    out = np.zeros_like(g.point)
    if not len(out):
        return out
    a, b = g.owner[g.i], g.owner[g.j]
    rotation = Rotation.from_quat(state.quaternion).as_matrix()
    inv_mass, inv_tensor = _inverse_properties(bodies, rotation)
    velocity = state.velocity + (inv_mass > 0)[:, None] * g.gravity * dt
    omega = state.omega.copy()
    relative = g.rel_velocity + ((inv_mass[b] > 0).astype(float)
                                 - (inv_mass[a] > 0))[:, None] * g.gravity * dt
    vn = np.sum(g.normal * relative, axis=1)
    active = np.flatnonzero((g.gap <= 0.) | (g.gap + vn * dt <= 0.))
    constraints = []
    labels = a * len(bodies) + b
    for pair in np.unique(labels[active]):
        for e in _manifold(g, active[labels[active] == pair]):
            s, t, n = a[e], b[e], g.normal[e]
            rs = _skew(g.point[e] - state.position[s])
            rt = _skew(g.point[e] - state.position[t])
            ks, kt = inv_tensor[s] @ rs, inv_tensor[t] @ rt
            k = (inv_mass[s] + inv_mass[t]) * np.eye(3) - rs @ ks - rt @ kt
            normal_mass = 1. / (n @ k @ n)
            # Predicted closing of an open gap, or bounded penetration recovery.
            target = -g.gap[e] / dt if g.gap[e] > 0 else min(-.18 * g.gap[e] / dt, 2.)
            if vn[e] < -.3:
                target = max(target, -bodies[s].restitution * bodies[t].restitution * vn[e])
            friction = np.sqrt(bodies[s].friction * bodies[t].friction)
            constraints.append((e, s, t, n, rs, rt, ks, kt, k, normal_mass, target, friction))
    for _ in range(8):
        for e, s, t, n, rs, rt, ks, kt, k, mn, target, friction in constraints:
            dv = velocity[t] - rt @ omega[t] - velocity[s] + rs @ omega[s]
            old_n = out[e] @ n
            new_n = max(0., old_n + (target - dv @ n) * mn)
            tangential = dv + k @ ((new_n - old_n) * n)
            tangential -= (tangential @ n) * n
            speed2 = tangential @ tangential
            jt = out[e] - old_n * n
            if speed2 > 1e-20:
                jt -= tangential * (speed2 / (tangential @ k @ tangential))
            jt *= min(1., friction * new_n / max(np.linalg.norm(jt), 1e-14))
            impulse = new_n * n + jt - out[e]
            velocity[s] -= inv_mass[s] * impulse
            velocity[t] += inv_mass[t] * impulse
            omega[s] -= ks @ impulse
            omega[t] += kt @ impulse
            out[e] += impulse
    return out


def step(bodies, state, dt, response=analytical, gravity=(0., 0., -9.81), margin=.03):
    if dt <= 0:
        raise ValueError("dt must be positive")
    g = graph(bodies, state, margin, gravity)
    impulse = np.asarray(response(bodies, state, g, dt), dtype=float)
    if impulse.shape != g.point.shape or not np.isfinite(impulse).all():
        raise ValueError("response must return one finite 3-vector per edge")
    rot = Rotation.from_quat(state.quaternion)
    r = rot.as_matrix()
    inv_mass, inv_tensor = _inverse_properties(bodies, r)
    moving = inv_mass > 0
    total = np.zeros_like(state.position, dtype=float)
    torque = np.zeros_like(total)
    for node, signed in [(g.i, -impulse), (g.j, impulse)]:
        owner = g.owner[node]
        np.add.at(total, owner, signed)
        np.add.at(torque, owner, np.cross(g.point - state.position[owner], signed))
    velocity = state.velocity + total * inv_mass[:, None] + moving[:, None] * g.gravity * dt
    position = state.position + moving[:, None] * velocity * dt
    w = state.omega + (inv_tensor @ torque[..., None])[..., 0]
    new_rot = Rotation.from_rotvec(w * dt * moving[:, None]) * rot
    # Transport angular momentum through the pose update (world-frame omega).
    local_tensor = np.array([body.inertia for body in bodies])
    inertia = r @ local_tensor @ r.transpose(0, 2, 1)
    momentum = (inertia @ state.omega[..., None])[..., 0] + torque
    rnew = new_rot.as_matrix()
    _, new_inverse = _inverse_properties(bodies, rnew)
    omega = np.where(moving[:, None], (new_inverse @ momentum[..., None])[..., 0], state.omega)
    return State(position, new_rot.as_quat(), velocity, omega)


def rollout(bodies, initial, dt, duration, response=analytical, gravity=(0., 0., -9.81),
            margin=.03):
    if dt <= 0 or duration < 0:
        raise ValueError("require dt > 0 and duration >= 0")
    steps = round(duration / dt)
    if not np.isclose(steps * dt, duration, rtol=1e-10, atol=1e-12):
        raise ValueError("duration must be a whole number of steps")
    states = [initial]
    for _ in range(steps):
        states.append(step(bodies, states[-1], dt, response, gravity, margin))
    return states
