"""Rebuild the small MOVi-A trajectory subset with only Python and NumPy."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parent
REV = 'e78514b479b11acfa5d23d28f1211d7830646ff9'
REPO = 'frankzydou/RigidFormer-MOVi'
DYNAMIC = ('positions', 'quaternions', 'velocities', 'angular_velocities')
STATIC = ('size', 'shape', 'mass', 'friction', 'restitution', 'recovered',
          'gravity', 'frame_rate', 'step_rate', 'floor_friction', 'floor_restitution')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def extract(row):
    arrays = {key: np.asarray(row[key]) for key in STATIC}
    arrays.update({key: np.asarray(row[key], dtype='<f4') for key in DYNAMIC})
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    target = parser.parse_args().destination
    if target.resolve() == ROOT:
        parser.error('choose a separate destination for independent verification')
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    for item in manifest['scenes']:
        url = (f"https://datasets-server.huggingface.co/rows?dataset={REPO}&config=movi_a"
               f"&split={item['split']}&offset={item['row']}&length=1&revision={REV}")
        with urlopen(url) as response:
            if response.headers.get('x-revision') != REV:
                raise ValueError(f'rows API did not serve requested revision {REV}')
            row = json.load(response)['rows'][0]['row']
        if (row['scene'], row['split']) != (item['scene'], item['split']):
            raise ValueError(f"unexpected scene at row {item['row']} of {item['split']}")
        dest = target / item['path']
        rebuilt = extract(row)
        with np.load(ROOT / item['path'], allow_pickle=False) as expected:
            for field in expected:
                np.testing.assert_array_equal(rebuilt[field], expected[field])
        dest.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(dest, **rebuilt)
    (target / 'meshes').mkdir(exist_ok=True, parents=True)
    for shape, checksum in manifest['mesh_sha256'].items():
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/assets/kubasic/{shape}/collision_geometry.obj'
        with urlopen(url) as response:
            data = response.read()
        if digest(data) != checksum:
            raise ValueError(f'wrong checksum for {shape}')
        (target / 'meshes' / f'{shape}.obj').write_bytes(data)


if __name__ == '__main__':
    main()
