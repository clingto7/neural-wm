"""Inspect a same-frame candidate graph and independently score observed transitions."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def mesh(shape):
    vertices, faces = [], []
    for line in (ROOT / 'meshes' / f'{shape}.obj').read_text().splitlines():
        fields = line.split()
        if fields[:1] == ['v']:
            vertices.append(list(map(float, fields[1:4])))
        if fields[:1] == ['f']:
            faces.append([int(token.split('/')[0])-1 for token in fields[1:]])
    return np.array(vertices), np.array(faces)


def sample(shape, count, body):
    vertices, faces = mesh(shape)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b-a, c-a), axis=1)
    rng = np.random.default_rng(100 + body)
    ids = rng.choice(len(area), count, p=area / area.sum())
    u, v = rng.random((2, count, 1))
    u = np.sqrt(u)
    return (1-u)*a[ids] + u*((1-v)*b[ids] + v*c[ids])


def world(points, position, quaternion):
    w, xyz = quaternion[0], quaternion[1:]
    return position + points + 2*np.cross(xyz, np.cross(xyz, points) + w*points)


def support_windows(data, length=24):
    """First qualifying full window for each phase; table is at z=0."""
    windows = []
    for phase in ('support', 'rest'):
        hits = []
        for i, shape in enumerate(data['shape']):
            points = mesh(shape)[0] * data['size'][i]
            pos = data['positions'][:, i]
            quat = data['quaternions'][:, i]
            z = np.array([world(points, p, q)[:, 2].min() for p, q in zip(pos, quat)])
            speed = np.linalg.norm(data['velocities'][:, i], axis=1)
            spin = np.linalg.norm(data['angular_velocities'][:, i], axis=1)
            slow = (speed < .03) & (spin < .08)
            ok = (abs(z) < .02) & (slow if phase == 'rest' else ~slow)
            valid = np.convolve(ok, np.ones(length+1), 'valid') == length+1
            if phase == 'support':
                # Require sustained load as well as proximity. Slow ballistic arcs can
                # spend the whole geometric window within two centimetres of the plane.
                dt = 1 / float(data['frame_rate'])
                gravity_z = float(data['gravity'][2])
                dv_z = np.diff(data['velocities'][:, i, 2].astype(float))
                loaded = dv_z - gravity_z * dt >= -0.5 * gravity_z * dt
                valid &= np.convolve(loaded, np.ones(length), 'valid') == length
            starts = np.flatnonzero(valid)
            if starts.size:
                hits.append((int(starts[0]), i))
        if hits:
            start, i = min(hits)
            windows.append(dict(phase=phase, start=start, end=start+length, bodies=[i]))
    return windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', nargs='?', default='movi_1')
    args = parser.parse_args()
    item = next(i for i in json.loads((ROOT/'manifest.json').read_text())['scenes']
                if i['scene'] == args.scene)
    data = dict(np.load(ROOT/item['path']))
    a, b = item['pair']
    print('frame,count,edges,min_distance_m,J_a_Ns,J_b_Ns,residual_Ns,delta_spin_a,delta_spin_b')
    for count in (128, 512):
        local = [sample(data['shape'][i], count, i)*data['size'][i] for i in (a, b)]
        for t in range(item['impact_frame']-3, item['impact_frame']+4):
            left, right = [world(points, data['positions'][t,i], data['quaternions'][t,i])
                           for i, points in zip((a,b),local)]
            distance = np.linalg.norm(left[:,None]-right, axis=-1)
            v = data['velocities'].astype(float)
            j = data['mass'][:,None]*(v[t+1]-v[t]-data['gravity']/data['frame_rate'])
            w = data['angular_velocities']
            dw = np.linalg.norm(w[t+1]-w[t],axis=1)
            values = [distance.min(),np.linalg.norm(j[a]),np.linalg.norm(j[b]),
                      np.linalg.norm(j[a]+j[b]),dw[a],dw[b]]
            print(t,count,(distance<=.15).sum(),*['%.6f'%x for x in values],sep=',')
    print(json.dumps(support_windows(data)))


if __name__ == '__main__':
    main()
