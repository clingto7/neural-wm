"""Compare M31 rows with the mesh pipeline's footprint partition on one public pair.

Run python -B geometry_ab.py public.jsonl fresh_dir, then for each snapshot:
python -B m32_demo.py replay fresh_dir/rows.json --steps 500 --tool-xyz fresh_dir/tool.json
python -B m32_demo.py replay fresh_dir/partition.json --steps 500 --tool-xyz fresh_dir/tool.json

Development diagnostic only. Both variants use the original M31 body frame and
one M32 inertial hypothesis. Neither the footprint comparison nor the synthetic
push (world metres, step starts every 2 ms) measures target accuracy.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import m31_world
import m32
from mesh_asset import partition


def compact(world):
    """Apply the legacy axis cuts to M31's measured XY grid, preserving its origin."""
    rows = np.asarray(world['boxes_m'])
    cell = world['cell_m']
    corner = rows[:, :2].min(axis=0)
    # Index relative to a measured cell corner, not the off-grid body centroid.
    bounds = np.rint((rows[:, [0, 1, 3, 4]] - np.tile(corner, 2)) / cell).astype(int)
    heights = np.zeros(bounds[:, 2:].max(axis=0)[::-1])
    for (x, y, right, top), h in zip(bounds, rows[:, 5]):
        heights[y:top, x:right] = h
    mask = heights > 0
    boxes = []
    for x, y, width, length in partition(mask):
        patch = heights[y:y+length, x:x+width]
        h = np.median(patch[patch > 0])
        lo = corner + cell*np.array([x, y])
        hi = corner + cell*np.array([x+width, y+length])
        boxes.append([*lo, 0., *hi, float(h)])
    return dict(world, boxes_m=boxes, proxy='mesh_asset.partition-median-height-v1')


def tool_path(world):
    """Approach the leftmost observed edge, sweep +80 mm at 0.1 m/s, hold 0.2 s."""
    boxes = np.asarray(world['boxes_m'])
    edge = boxes[boxes[:, 0] == boxes[:, 0].min()]
    row = edge[len(edge)//2]
    start = np.asarray(world['origin_m']) + [row[0]-.03, (row[1]+row[4])/2, .025]
    track = np.tile(start, (500, 1))
    track[:, 0] += np.minimum(np.arange(500), 400)*.0002
    return track.tolist()


def register_prior(world, path):
    """Diagnostic only. Assume an already upright M1 mesh with known yaw."""
    with np.load(path,allow_pickle=False) as data:
        boxes = data["boxes"]
        vertices,faces = data["vertices"],data["faces"]
        height = float(data["height"])
    lo, hi = boxes[:,:2]-boxes[:,2:], boxes[:,:2]+boxes[:,2:]
    measured = np.asarray(world["boxes_m"])
    lower, upper = measured[:,:2].min(0), measured[:,3:5].max(0)
    h = float(np.median(measured[:,5]))
    if (not np.isfinite(boxes).all() or not np.isfinite(vertices).all() or
            not np.isfinite(height) or height<=0 or np.any(hi<=lo)):
        raise ValueError("invalid legacy proxy")
    scale = (upper-lower)/(hi.max(0)-lo.min(0))
    def align(x):
        return (x-lo.min(0))*scale+lower
    proxy = np.column_stack((align(lo),np.zeros(len(lo)),align(hi),np.full(len(lo),h)))
    mesh = np.column_stack((align(vertices[:,:2]),(vertices[:,2]/height+.5)*h))
    result = dict(world, boxes_m=proxy.tolist(),prior="M1 registered asset, known axes",
                  asset_sha256=m31_world.file_hash(path))
    return result,mesh,faces


def build(log, out, mass=.2, prior=None):
    out.mkdir(parents=True)
    rows = m31_world.build(log, out/'rows')
    alternative = compact(rows)
    folder = out/'partition'
    folder.mkdir()
    _, frames = m31_world.select(log, rows['line'], rows['top_index'])
    m31_world.export(folder, alternative, frames)
    (folder/'world.json').write_text(json.dumps(alternative, indent=2))
    belief = m32.initialize(rows, mass=mass, opened=['table_friction'])
    if prior is not None:
        asset,verts,faces = register_prior(rows,prior)
        np.savez_compressed(out/'prior_mesh.npz',vertices=verts,faces=faces)
        (out/'prior.json').write_text(json.dumps(m32.snapshot(asset,belief),allow_nan=False))
    area = {}
    for name, world in [('rows', rows), ('partition', alternative)]:
        saved = m32.snapshot(world, belief)
        (out/f'{name}.json').write_text(json.dumps(saved, indent=2, allow_nan=False))
        boxes = np.asarray(world['boxes_m'])
        area[name] = float(np.prod(boxes[:, 3:5]-boxes[:, :2], axis=1).sum())
    (out/'tool.json').write_text(json.dumps(tool_path(rows)))
    # Each disjoint partition rectangle encloses all occupied cells in its slice.
    return dict(input_sha256=rows['input_sha256'], line=rows['line'], time_s=rows['time_s'],
                rows_boxes=len(rows['boxes_m']), partition_boxes=len(alternative['boxes_m']),
                footprint_m2=area, footprint_iou_vs_rows=area['rows']/area['partition'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--prior',type=Path,help='Optional separate M1 asset, disallowed for blind trials')
    parser.add_argument('--mass', type=float, default=.2)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
