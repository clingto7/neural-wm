"""Observability diagnostic, using only a seed cloud and fixed-camera training RGB."""
import json
from pathlib import Path
import sys
import numpy as np
from candidate import propose


def estimate(center, clip, action):
    # Fixed window for v1. A static camera and a single moving object allow a
    # temporal median background. Avoid assuming a foreground color or mask.
    frames = clip['rgb'][:13].astype(float)
    t = clip['t'][3:13]
    v, k = clip['V'], clip['K']
    eye = -v[:3, :3].T @ v[:3, 3]
    background = np.median(frames, axis=0)
    vector = np.array(action['vector_world'])
    direction = vector / np.linalg.norm(vector)
    up = np.array([0., 0., 1.])
    normal = np.cross(direction, up)
    if abs(normal @ (center-eye)) < 1e-5:
        raise ValueError('Flight plane cannot be triangulated from this view')
    xyz = []
    for frame in frames[3:]:
        y, x = np.where(np.max(abs(frame-background), axis=-1) > 30)
        if not len(x):
            raise ValueError('Missing motion evidence')
        ray = v[:3, :3].T @ np.linalg.solve(k, [x.mean()+.5, y.mean()+.5, 1.])
        xyz.append(eye + ray * (normal @ (center-eye))/(normal @ ray))
    displacement = np.asarray(xyz)-center
    speed = t @ (displacement @ direction) / (t @ t)
    gravity = -2 * (t**2 @ displacement[:, 2]) / (t**2 @ t**2)
    mass = None
    if action['kind'] == 'impulse_N_s':
        mass = np.linalg.norm(vector)/speed
    elif action['kind'] != 'velocity_m_s':
        raise ValueError('Unsupported action')
    return dict(speed_m_s=float(speed), gravity_m_s2=float(gravity),
                mass_kg=None if mass is None else float(mass))


def fit(root, asset):
    with np.load(asset) as cloud:
        _, center, _, _ = propose(cloud['xyz_m'])
    estimates = {}
    actions = json.loads((root/'manifest.json').read_text())['actions']
    for name, action in actions.items():
        if action['split'] == 'train':
            with np.load(root/'train'/f'{name}.npz') as clip:
                estimates[name] = estimate(center, clip, action)
    return center, estimates


if __name__ == '__main__':
    print(json.dumps(fit(Path(sys.argv[1]), sys.argv[2])[1], indent=2))
