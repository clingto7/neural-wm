"""One-ball-v1 reference generator. Never import this module from calibration."""
import argparse
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np

W, H, FPS, HZ, N = 384, 216, 30, 960, 31
SIZE = np.array([4., 4., 2.6])
LOW = np.array([-2., -2., 0.])
HIGH = LOW + SIZE
RADIUS, MASS = .12, .20
START = np.array([-.35, 0., 1.05])
EYES = [[0., -1.88, 1.16], [1.65, .95, 1.35], [-1.75, .9, .92]]
ACTIONS = {
    'velocity': ('train', 'velocity_m_s', [.76, 0., 0.]),
    'impulse': ('train', 'impulse_N_s', [.22, 0., 0.]),
    'reverse': ('dev', 'impulse_N_s', [-.13, .065, 0.]),
}


def numbers(x):
    return ' '.join(map(str, x))


def rollout(kind, vector, mass=MASS):
    planes = []
    for side, normal in [(LOW, 1), (HIGH, -1)]:
        for i, axis in enumerate(np.eye(3)):
            planes.append(f'<geom type="plane" size="0 0 .01" pos="{numbers(side[i]*axis)}" '
                          f'zaxis="{numbers(normal*axis)}"/>')
    xml = f"""<mujoco>
    <option timestep="{1/HZ}" gravity="0 0 -9.81" cone="elliptic"/>
    <default><geom friction=".15 .001 .001" solref="-50000 -38"/></default>
    <worldbody>{''.join(planes)}
      <body pos="{numbers(START)}"><freejoint/>
        <geom type="sphere" size="{RADIUS}" mass="{mass}"/>
      </body>
    </worldbody></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(model)
    if kind == 'velocity_m_s':
        d.qvel[:3] = vector
    elif kind == 'impulse_N_s':
        d.qvel[:3] = np.asarray(vector) / mass
    else:
        raise ValueError(kind)
    poses = [d.qpos.copy()]
    contact_ticks = []
    for tick in range((N-1)*(HZ//FPS)):
        mj.mj_step(model, d)
        if d.ncon:
            contact_ticks.append(tick)
        if (tick+1) % (HZ//FPS) == 0:
            poses.append(d.qpos.copy())
    return np.array(poses), np.array(contact_ticks, dtype=int)


def camera(eye):
    eye = np.asarray(eye)
    z = np.array([0., 0., .62]) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0., 0., 1.])
    x /= np.linalg.norm(x)
    V = np.eye(4)
    V[:3, :3] = [x, np.cross(z, x), z]
    V[:3, 3] = -V[:3, :3] @ eye
    K = np.array([[255., 0., W/2], [0., 255., H/2], [0., 0., 1.]])
    return V, K


class View:
    """Pinhole rays with camera z=1. Intersection distance in this basis is optical depth."""
    def __init__(self, eye):
        self.eye = np.array(eye)
        self.V, self.K = camera(eye)
        y, x = np.mgrid[:H, :W]
        pixel = np.stack([x+.5, y+.5, np.ones_like(x)], -1)
        self.ray = pixel @ np.linalg.inv(self.K).T @ self.V[:3, :3]
        self.a = (self.ray**2).sum(-1)
        with np.errstate(divide='ignore'):
            bounds = np.where(self.ray > 0, HIGH, LOW)
            hits = np.where(self.ray == 0, np.inf, (bounds-self.eye)/self.ray)
        self.depth = hits.min(-1)
        xyz = self.eye + self.depth[..., None]*self.ray
        axis = hits.argmin(-1)
        # Stationary matte room, no moving shadows or external textures.
        palette = np.array([[137, 171, 183], [211, 221, 214], [205, 176, 138]])
        color = palette[axis].astype(float)
        floor = (axis == 2) & (xyz[..., 2] < .01)
        seam = np.any(np.abs((xyz[..., :2]+.25) % .5-.25) < .003, axis=-1)
        color[floor & seam] *= .86
        color[(axis != 2) & (xyz[..., 2] < .065)] *= .72
        shade = .91 + .045*xyz[..., 2] - .04*xyz[..., 0]
        self.bg = np.uint8(np.clip(color * shade[..., None], 0, 255))

    def render(self, pose):
        offset = pose[:3]-self.eye
        b = self.ray @ offset
        disc = b*b-self.a*(offset @ offset-RADIUS**2)
        depth = (b-np.sqrt(np.maximum(0., disc)))/self.a
        front = (disc >= 0) & (depth > 0) & (depth < self.depth)
        normal = (self.ray[front]*depth[front, None]-offset)/RADIUS
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, pose[3:])
        local = normal @ rot.reshape(3, 3)
        color = np.tile([223., 74., 35.], (len(normal), 1))
        color[abs(local[:, 2]-.26) < .075] = [255., 235., 179.]
        color[local[:, 1] < -.963] = [65., 42., 39.]
        light = .63 + .37*np.maximum(0., normal @ [-.48, -.6, .64])
        rgb = self.bg.copy()
        rgb[front] = np.uint8(np.clip(color * light[:, None], 0, 255))
        return rgb, np.where(front, depth, self.depth).astype('f4')


def capture(root):
    root.mkdir(parents=True, exist_ok=False)
    for folder in ('static', 'train', 'dev', 'oracle'):
        (root/folder).mkdir()
    views = [View(eye) for eye in EYES]
    for i, view in enumerate(views):
        rgb, z = view.render(np.r_[START, 1., 0., 0., 0.])
        np.savez_compressed(root/'static'/f'{i}.npz', rgb=rgb, z=z, V=view.V, K=view.K)
    view = views[0]
    meta = dict(version='one-ball-v1', frame='world_xyz_z_up', meters_per_unit=1,
                camera='V world to camera, x right y down z forward, pixel centers +0.5',
                depth='optical z in meters', fps=FPS, frames=[0, N-1],
                time_zero='static pose, initially at rest, action at COM before first step',
                actions={})
    for name, (split, kind, vec) in ACTIONS.items():
        meta['actions'][name] = dict(split=split, kind=kind, vector_world=vec)
        poses, ticks = rollout(kind, vec)
        frames = np.stack([view.render(p)[0] for p in poses])
        np.savez_compressed(root/split/f'{name}.npz', rgb=frames, t=np.arange(N)/FPS,
                            K=view.K, V=view.V)
        np.savez(root/'oracle'/f'{name}.npz', qpos=poses, contact_ticks=ticks, hz=HZ,
                 mass_kg=MASS, radius_m=RADIUS)
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                        '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-pix_fmt', 'yuv420p',
                        '-crf', '16', str(root/f'{name}.mp4')], input=frames.tobytes(), check=True)
    (root/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    capture(parser.parse_args().output)
