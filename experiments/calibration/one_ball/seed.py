"""Anonymous RGB-D backprojection. No simulator, action, mask or scene dependency."""
import argparse
from pathlib import Path
import numpy as np


def unproject(z, K, V):
    """Optical-axis depth in meters, camera x right, y down, z forward."""
    y, x = np.where(np.isfinite(z) & (z > 0))
    uv1 = np.stack([x+.5, y+.5, np.ones_like(x)], axis=1)
    xyz = (uv1 @ np.linalg.inv(K).T)*z[y, x, None]
    return (xyz-V[:3, 3]) @ V[:3, :3], (y, x)


def seed(inputs, pitch=.01):
    points, colors = [], []
    for path in inputs:
        with np.load(path, allow_pickle=False) as data:
            xyz, pixels = unproject(data['z'], data['K'], data['V'])
            points.append(xyz)
            colors.append(data['rgb'][pixels])
    xyz, rgb = np.concatenate(points), np.concatenate(colors)
    if not len(xyz):
        raise ValueError('No valid RGB-D samples')
    # One observed point per voxel. Same sampling rule regardless of color or object.
    _, keep = np.unique(np.floor(xyz/pitch).astype(np.int64), axis=0, return_index=True)
    n = len(keep)
    return dict(xyz_m=xyz[keep].astype('f4'), rgb=rgb[keep].astype('f4')/255,
                scale_m=np.full((n, 3), pitch*.65, dtype='f4'),
                quat_wxyz=np.tile(np.array([1, 0, 0, 0], dtype='f4'), (n, 1)),
                opacity=np.full(n, .8, dtype='f4'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('views', type=Path, nargs='+')
    args = parser.parse_args()
    cloud = seed(args.views)
    with args.output.open('xb') as f:
        np.savez_compressed(f, **cloud)
    print(args.output, len(cloud['xyz_m']), 'seeds')
