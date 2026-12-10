"""Rebuild the frozen MOVi-A cohort or full official splits from verified Parquet shards."""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

FIXTURES = Path(__file__).resolve().parents[1] / 'data'
sys.path.insert(0, str(FIXTURES))
from fetch import DYNAMIC, STATIC, REPO, REV, extract
from audit import mesh as read_mesh

mesh = lru_cache(maxsize=None)(read_mesh)

COUNTS = {'train': 64, 'validation': 12, 'test': 16}

SHARDS = {
    'train': ('train-00000-of-00004.parquet', '849d9271dce2e3424c6622a8b6f30c125cf9b4b5e26c0365a33f8b1b4c4bec5c'),
    'validation': ('validation-00000-of-00001.parquet', 'cc9cdbc59bf521a02c4eea12d7a2008aa831bad01611db7a0c3990af3b424bef'),
    'test': ('test-00000-of-00001.parquet', 'ed04c1509185ebfdfc227f39e3768dcb1db4a1a4bc1bb65e5d3680db6a7b8770'),
}


FULL_COUNTS = {'train': 960, 'validation': 120, 'test': 120}
EXTRA_TRAIN = [
    ('train-00001-of-00004.parquet', '894633727662fabb1dc70f23aff71b41f1b9d3e473844e1f17312c50a2810247'),
    ('train-00002-of-00004.parquet', 'bf337d59c8011b36cf5e0ac4526abd1ee24332ef971c821f6898c0edf6e61c7a'),
    ('train-00003-of-00004.parquet', 'c1432d53e3d5a724de27023f9f83dd0a087f5878410f1db7ed768e2657f5b6d4'),
]


def quote_path(path):
    return "'" + str(path).replace("'", "''") + "'"


def shard_rows(root, name, checksum, limit, duckdb):
    shard = root / name
    if not shard.exists() or hashlib.sha256(shard.read_bytes()).hexdigest() != checksum:
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/data/movi_a/{name}'
        with tempfile.TemporaryDirectory(dir=root) as work:
            part = Path(work) / name
            subprocess.run(['curl', '-fsSL', '--retry', '4', '--retry-all-errors',
                            url, '-o', str(part)], check=True)
            if hashlib.sha256(part.read_bytes()).hexdigest() != checksum:
                raise ValueError(f'wrong checksum for {name}')
            part.replace(shard)
    columns = ('scene', 'split') + STATIC + DYNAMIC
    if duckdb:
        with tempfile.TemporaryDirectory(dir=root) as work:
            dest = Path(work) / 'rows.ndjson'
            query = (f"COPY (SELECT {', '.join(columns)} FROM read_parquet({quote_path(shard)}, "
                     f"file_row_number=true) ORDER BY file_row_number LIMIT {limit}) "
                     f"TO {quote_path(dest)} (FORMAT JSON)")
            subprocess.run([duckdb, '-c', query], check=True)
            with dest.open() as source:
                yield from (json.loads(line) for line in source)
    else:
        import pyarrow.parquet as pq
        produced = 0
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=4, columns=list(columns)):
            for row in batch.to_pylist():
                yield row
                produced += 1
                if produced == limit:
                    return


def validate(data):
    n = len(data['shape'])
    for name in DYNAMIC:
        components = 4 if name == 'quaternions' else 3
        if data[name].shape != (480, n, components) or not np.isfinite(data[name]).all():
            raise ValueError(f'invalid {name}')
    if not np.allclose(np.linalg.norm(data['quaternions'], axis=-1), 1, atol=1e-4):
        raise ValueError('invalid quaternions')
    if (data['frame_rate'], data['step_rate']) != (240, 2400):
        raise ValueError('unexpected rates')
    for key in ('mass', 'size', 'friction', 'restitution'):
        if data[key].shape != (n,) or not np.isfinite(data[key]).all():
            raise ValueError(key)
    if data['gravity'].shape != (3,) or not np.isfinite(data['gravity']).all():
        raise ValueError('invalid gravity')
    if np.min(data['mass']) <= 0 or np.min(data['size']) <= 0:
        raise ValueError('invalid rigid body')


def bottom_heights(data, mesh_loader=mesh):
    heights = []
    for i, shape in enumerate(data['shape']):
        vertices = mesh_loader(shape)[0] * data['size'][i]
        w, x, y, z = data['quaternions'][:, i].astype(float).T
        axis = np.stack((2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), axis=1)
        heights.append(data['positions'][:, i, 2] + np.einsum('ti,vi->tv', axis, vertices).min(axis=1))
    return np.stack(heights, axis=1)


def ground_windows(data, bottom):
    slow = ((np.linalg.norm(data['velocities'], axis=-1) < .03) &
            (np.linalg.norm(data['angular_velocities'], axis=-1) < .08))
    gz = data['gravity'][2] / data['frame_rate']
    loaded = np.diff(data['velocities'][..., 2].astype(float), axis=0) - gz >= -.5 * gz
    windows = []
    for phase in ('support', 'rest'):
        valid = (abs(bottom) < .02) & (slow if phase == 'rest' else ~slow)
        starts = np.lib.stride_tricks.sliding_window_view(valid, 25, axis=0).all(axis=-1)
        starts &= np.lib.stride_tricks.sliding_window_view(loaded, 24, axis=0).all(axis=-1)
        hits = np.argwhere(starts)
        if hits.size:
            t, i = map(int, hits[0])
            windows.append(dict(phase=phase, start=t, end=t+24, bodies=[i]))
    return windows


def events(data, bottom, mesh_loader=mesh):
    v = data['velocities'].astype(float)
    impulse = data['mass'][:, None] * (np.diff(v, axis=0) - data['gravity']/data['frame_rate'])
    strengths = np.linalg.norm(impulse, axis=-1)
    spin = np.linalg.norm(np.diff(data['angular_velocities'].astype(float), axis=0), axis=-1)
    centers = data['positions']
    radii = [np.linalg.norm(mesh_loader(s)[0], axis=1).max() * scale
             for s, scale in zip(data['shape'], data['size'])]
    clear = (centers[..., 2] > .85) & (bottom > .005)
    active = clear[:-1] & clear[1:] & (strengths > .3)
    hits = []
    for a, b in zip(*np.triu_indices(len(radii), 1)):
        opposing = np.linalg.norm(impulse[:, a] + impulse[:, b], axis=1) < .001
        nearby = np.linalg.norm(centers[:-1, a] - centers[:-1, b], axis=1) <= (
            radii[a] + radii[b] + np.linalg.norm(v[:-1, a]-v[:-1, b], axis=1)/data['frame_rate'] + .02)
        frames = np.flatnonzero(active[:, a] & active[:, b] & opposing & nearby
                                & (spin[:, a] + spin[:, b] > 1))
        hits.extend(dict(frame=int(t), pair=[int(a), int(b)]) for t in frames)
    return sorted(hits, key=lambda e: (e['frame'], e['pair']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--duckdb', help='DuckDB CLI path, as an alternative to Python pyarrow')
    parser.add_argument('--full', action='store_true', help='Extract all 1,200 official scenes')
    args = parser.parse_args()
    counts = FULL_COUNTS if args.full else COUNTS
    root = args.destination.resolve()
    if root == FIXTURES or FIXTURES in root.parents:
        parser.error('use a separate runtime directory')
    root.mkdir(exist_ok=True, parents=True)
    previous = root / 'manifest.json'
    if previous.exists() and json.loads(previous.read_text()).get('counts') != counts:
        parser.error('choose a separate destination for a different cohort')
    source = json.loads((FIXTURES / 'manifest.json').read_text())
    known = {(r['split'], r['row']): r for r in source['scenes']}
    for name, checksum in source['mesh_sha256'].items():
        if hashlib.sha256((FIXTURES / 'meshes' / f'{name}.obj').read_bytes()).hexdigest() != checksum:
            raise ValueError(f'wrong bundled mesh checksum for {name}')
    shutil.copytree(FIXTURES / 'meshes', root / 'meshes', dirs_exist_ok=True)

    def prepare(split, index, row):
        scene, data = row['scene'], extract(row)
        if row['split'] != split:
            raise ValueError(f'wrong official split for {scene}')
        old = known.get((split, index))
        if old:
            if old['scene'] != scene:
                raise ValueError(f'fixture identity mismatch at {split}/{index}')
            with np.load(FIXTURES / old['path'], allow_pickle=False) as archive:
                for key in archive:
                    np.testing.assert_array_equal(data[key], archive[key])
        validate(data)
        path = Path('scenes') / split / (scene + '.npz')
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as work:
            tmp = Path(work) / dest.name
            if old:
                shutil.copyfile(FIXTURES / old['path'], tmp)
            else:
                np.savez_compressed(tmp, **data)
            tmp.replace(dest)
        bottom = bottom_heights(data)
        hits = events(data, bottom)
        primary = dict(frame=old['impact_frame'], pair=old['pair']) if old else next(iter(hits), {})
        if old and primary not in hits:
            raise ValueError(f'fixture event failed frozen rule: {scene}')
        return dict(split=split, row=index, scene=scene, path=str(path), pair=primary.get('pair'),
                    impact_frame=primary.get('frame'), events=hits, objects=len(data['shape']),
                    recovered_objects=int(np.sum(data['recovered'])), windows=ground_windows(data, bottom),
                    sha256=hashlib.sha256(dest.read_bytes()).hexdigest())

    rows = []
    used_shards = {}
    for split, count in counts.items():
        shards = [SHARDS[split]]
        if args.full and split == 'train':
            shards.extend(EXTRA_TRAIN)
        offset = 0
        for name, checksum in shards:
            used_shards[name] = checksum
            requested = count // len(shards)
            source_rows = shard_rows(root, name, checksum, requested, args.duckdb)
            subset = [prepare(split, offset+i, row) for i, row in enumerate(source_rows)]
            if len(subset) != requested:
                raise ValueError(f'wrong row count in {name}')
            rows.extend(subset)
            offset += requested
    if len(set(r['scene'] for r in rows)) != len(rows):
        raise ValueError('scene repeated across rows/splits')
    manifest = dict(dataset=REPO, config='movi_a', revision=REV, counts=counts,
                    split_source='dataset_split_MoviA_1200.json',
                    shards=used_shards,
                    selection=('All upstream rows within each published split.' if args.full else
                               'First contiguous upstream offsets within each published split.'),
                    unavailable=['solver contact points', 'direct pair event labels', 'per-edge impulses',
                                 'substep histories', 'simulator inertia tensors'],
                    labels='Inferred two-body impulse steps. Null primary event means no qualifying step.',
                    mesh_sha256=source['mesh_sha256'], scenes=rows)
    tmp = root / 'manifest.json.tmp'
    tmp.write_text(json.dumps(manifest, indent=2) + '\n')
    tmp.replace(root / 'manifest.json')
    print({s: sum(bool(r['events']) for r in rows if r['split'] == s) for s in counts})


if __name__ == '__main__':
    main()
