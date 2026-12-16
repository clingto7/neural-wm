"""Offline v1 acceptance tests. Only this evaluator and capture know the oracle."""
import json
from pathlib import Path
import sys
import numpy as np
from capture import ACTIONS, FPS, HZ, MASS, N, RADIUS, START, rollout
from candidate import propose
from flight import fit
from seed import seed, unproject


def check(root):
    paths = sorted((root/'static').glob('*.npz'))
    assert len(paths) == 3
    for path in paths:
        with np.load(path) as view:
            assert set(view.files) == {'rgb', 'z', 'V', 'K'}
            xyz, (y, x) = unproject(view['z'], view['K'], view['V'])
            assert len(xyz) == view['z'].size
            camera = xyz @ view['V'][:3, :3].T + view['V'][:3, 3]
            uvz = camera @ view['K'].T
            np.testing.assert_allclose(uvz[:, :2]/uvz[:, 2:], np.c_[x+.5, y+.5], atol=1e-8)
            np.testing.assert_allclose(camera[:, 2], view['z'][y, x], atol=1e-8)
    for name, views in [('single', paths[:1]), ('multi', paths)]:
        expected = seed(views)
        with np.load(root/f'{name}.npz') as cloud:
            assert set(cloud.files) == set(expected)
            for key, values in expected.items():
                np.testing.assert_array_equal(cloud[key], values)
            planes, center, radius, mask = propose(cloud['xyz_m'][::-1])
            np.testing.assert_allclose(center, START, atol=1e-5)
            assert abs(radius-RADIUS) < 1e-5 and (2, 0.) in planes
            print(name, len(mask), 'points,', mask.sum(), 'sphere samples, radius', radius)
    # Freeze all estimates before accessing evaluation labels.
    center, params = fit(root, root/'single.npz')
    assert set(params) == {'velocity', 'impulse'}
    assert params['velocity']['mass_kg'] is None
    assert abs(params['impulse']['mass_kg']-MASS) < .01
    print(json.dumps(params, indent=2))
    with np.load(paths[0]) as first:
        rgb0 = first['rgb']
    for name, (split, kind, vec) in ACTIONS.items():
        with np.load(root/split/f'{name}.npz') as clip:
            assert set(clip.files) == {'rgb', 't', 'V', 'K'}
            np.testing.assert_array_equal(clip['rgb'][0], rgb0)
            np.testing.assert_allclose(clip['t'], np.arange(N)/FPS)
        with np.load(root/'oracle'/f'{name}.npz') as truth:
            q, hits = rollout(kind, vec)
            np.testing.assert_allclose(truth['qpos'], q, atol=1e-10)
            np.testing.assert_array_equal(truth['contact_ticks'], hits)
            assert 12*HZ//FPS < hits[0] < (N-1)*HZ//FPS
            other, _ = rollout(kind, vec, mass=.30)
            shift = np.linalg.norm(q[12, :3]-other[12, :3])
            if kind == 'velocity_m_s':
                assert shift < 1e-9
            else:
                assert shift > .05
            print(name, 'first contact tick', hits[0], 'mass sensitivity at frame 12 (m)', shift)
    # Independent dev impulse, analytic free flight only. No contact model fit.
    manifest = json.loads((root/'manifest.json').read_text())
    action = np.array(manifest['actions']['reverse']['vector_world'])
    with np.load(root/'oracle/reverse.npz') as test:
        ref = test['qpos'][:13, :3]
    t = np.arange(13)[:, None]/FPS

    def rmse(mass, gravity):
        pred = center + t*action/mass - .5*t*t*np.array([0., 0., gravity])
        return 100*np.sqrt(((pred-ref)**2).sum(1).mean())

    fixed = rmse(.30, 9.81)
    mass, gravity = params['impulse']['mass_kg'], params['velocity']['gravity_m_s2']
    fitted = rmse(mass, gravity)
    print('dev flight RMSE (cm): fixed', fixed, 'gravity only', rmse(.30, gravity),
          'mass only', rmse(mass, 9.81), 'both', fitted)
    assert fitted < fixed and fitted < .5


if __name__ == '__main__':
    check(Path(sys.argv[1]))
