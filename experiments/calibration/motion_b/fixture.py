"""Private reference generation for motion-b-v1. No estimator imports."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'one_ball'))
from capture import View, EYES, START, ACTIONS, HZ, FPS, N, MASS, rollout
from seed import seed


def generate(root):
    root.mkdir(exist_ok=False, parents=True)
    # Controls change only the reference scene. Equal-radius lobes form one
    # asymmetric rigid solid. Its spin and all control paths are prescribed.
    t = np.arange(N)/FPS
    q0 = np.tile([*START, 1., 0., 0., 0.], (N, 1))
    first = q0.copy()
    first[:, :3] += t[:, None]*[.63, -.14, -.31]
    second = q0.copy()
    second[:, :3] = [.54, .12, .51]+t[:, None]*[-.43, -.32, .66]
    separated = second.copy()
    separated[:, 1] += .36
    assert np.min(np.linalg.norm(separated[:, :3]-first[:, :3],axis=1)) > .24
    spin = Rotation.from_rotvec(t[:, None]*[.44, .75, .23])
    lobes = []
    for offset in [[0, 0, 0], [.18, 0, 0], [0, .04, -.16]]:
        q = first.copy()
        q[:, :3] += spin.apply(offset)
        q[:, 3:] = np.roll(spin.as_quat(), 1, axis=1)
        lobes.append(q)
    cases = dict(still=[[q0]], bent=[lobes], pair=[[first], [separated]], crossing=[[first], [second]])
    contacts = {}
    for name, (_, kind, vec) in ACTIONS.items():
        path, contacts[name] = rollout(kind, vec)
        cases[name] = [[path]]
    render_cases(root, cases, contacts)


def render_cases(root, cases, contacts):
    views = list(map(View, EYES))
    t = np.arange(N)/FPS
    for name, bodies in cases.items():
        folder = root/name
        folder.mkdir()
        sources = []
        masks = []
        for i, view in enumerate(views):
            frames, labels = [], []
            for frame in range(N):
                z, rgb = view.depth.astype('f4'), view.bg.copy()
                label = np.zeros_like(z, dtype='i2')
                for k, body in enumerate(bodies, 1):
                    for path in body:
                        c, depth = view.render(path[frame])
                        visible = depth < z
                        rgb[visible], z[visible], label[visible] = c[visible], depth[visible], k
                if frame == 0:
                    sources.append(folder/f'static{i}.npz')
                    np.savez_compressed(sources[-1], z=z, rgb=rgb, V=view.V, K=view.K)
                frames.append(rgb)
                labels.append(label)
            masks.append(labels)
            np.savez_compressed(folder/f'view{i}.npz', rgb=frames, V=view.V, K=view.K, t=t)
        # Bind direct ray-hit labels only in the isolated evaluation data.
        for mode, paths in [('mono', sources[:1]), ('multi', sources)]:
            cloud = seed(paths)
            xyz = cloud['xyz_m']
            labels = np.zeros(len(xyz), dtype='i2')
            for i, view in enumerate(views[:len(paths)]):
                p = (xyz @ view.V[:3, :3].T + view.V[:3, 3]) @ view.K.T
                x, y = np.floor(p[:, :2]/p[:, 2:]).astype(int).T
                h, w = view.depth.shape
                ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                j = np.flatnonzero(ok)
                z = np.load(paths[i])['z']
                j = j[abs(z[y[j], x[j]]-p[j, 2]) < 1e-5]
                labels[j] = masks[i][0][y[j], x[j]]
            order = np.random.default_rng(128).permutation(len(xyz))
            np.savez_compressed(folder/f'{mode}.npz', **{k:v[order] for k,v in cloud.items()})
            np.savez_compressed(folder/f'truth-{mode}.npz', labels=labels[order],
                                poses=[b[0] for b in bodies], hits=contacts.get(name, []),
                                hz=HZ, mass=MASS)
        if name in ACTIONS:
            split, kind, vec = ACTIONS[name]
            (folder/'action.json').write_text(json.dumps(dict(split=split, kind=kind, vector=vec)))
        print(name, flush=True)


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
