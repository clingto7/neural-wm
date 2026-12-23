"""Offline developer comparison on an archived public sweep, never on station state."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import m32
import m4_replay as replay
from geometry_ab import compact
from m31_world import build, file_hash
from m33 import load_clip
from target_client import decode_camera


def historical(saved, tcp):
    import torch
    from inertial import rollout
    w = saved['world']
    with torch.no_grad():
        xy, angle = zip(*rollout(torch.as_tensor(w['boxes_m'], dtype=torch.float64), torch.as_tensor(w['origin_m'], dtype=torch.float64),
                                 torch.from_numpy(tcp), saved['belief']['values']))
    return np.column_stack((np.stack(xy), np.stack(angle)))


def errors(q, base):
    diff = q - base
    return dict(xy_rmse_mm=float(1000*np.sqrt(np.mean(np.sum(diff[:, :2]**2, axis=1)))),
                yaw_rmse_deg=float(np.rad2deg(np.sqrt(np.mean(np.angle(np.exp(1j*diff[:, 2]))**2)))))


def overlay(world, clip, profiles, path):
    images = []
    for frame, index in zip(clip['frames'], clip['indices']):
        rgb, _ = decode_camera(frame)
        view = Image.fromarray(rgb)
        w, h = view.size
        row = Image.new("RGB", (w*len(profiles), h))
        for col, (name, poses) in enumerate(profiles.items()):
            panel = view.copy()
            pen = ImageDraw.Draw(panel)
            x, y, a = poses[index]
            c, s = np.cos(a), np.sin(a)
            for l, b, _, r, t, z in world['boxes_m']:
                xy = np.array([[l,b],[l,t],[r,t],[r,b],[l,b]]) @ [[c,s],[-s,c]] + [x,y]
                xyz = np.column_stack((xy, np.full(5, z+world['origin_m'][2]), np.ones(5)))
                camera = xyz @ np.linalg.inv(frame['world_T_camera']).T
                uv = camera[:, :3] @ np.asarray(frame['K']).T
                pen.line(list(map(tuple, uv[:, :2]/uv[:, 2:])), fill='yellow')
            pen.text((3, 3), f"{name} {frame['time_s']:.2f}s", fill="white")
            row.paste(panel, (w*col, 0))
        images.append(row)
    times = np.rint(1000*np.diff(clip['times'])).astype(int)
    images[0].save(path, save_all=True, append_images=images[1:], duration=[*times, 500], loop=0)


def compare(saved, source, out):
    clip = load_clip(source)
    m = replay.model(saved)
    steps = replay.motion(clip['tcp'], m.opt.timestep)
    q = replay.simulate(m, steps)
    native = replay.native(m, steps)
    profiles = dict(MJX=replay.planar(q), MuJoCo=replay.planar(native),
                    M3=historical(saved, clip['tcp']))
    summary = dict(source=file_hash(source), frames=clip['frame_ids'].tolist(),
                   times_s=clip['times'].tolist(), encoder_indices=clip['indices'].tolist(),
                   dt_s=m.opt.timestep, jax=replay.jax.__version__, mujoco=replay.mj.__version__,
                   against_mjx={k:errors(p, profiles['MJX']) for k,p in profiles.items() if k!='MJX'})
    out.mkdir()
    np.savez(out/'trace.npz', tcp_m=clip['tcp'], mjx_xyz_wxyz=q, native_xyz_wxyz=native,
             time_s=clip['times'][0]+np.arange(len(q))*.01, **profiles)
    overlay(saved['world'], clip, profiles, out/'overlay.gif')
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(source.parent.name, summary['against_mjx'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train', type=Path)
    parser.add_argument('held', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    world = compact(build(args.train, args.out/'geometry', line=1))
    belief = m32.initialize(world, mass=.22, opened=[],
                            values=dict(com_x=0., com_y=0., table_friction=.4, tool_friction=.45))
    saved = m32.snapshot(world, belief)
    (args.out/'snapshot.json').write_text(json.dumps(saved, indent=2))
    compare(saved, args.train, args.out/'train')
    compare(saved, args.held, args.out/'held')
