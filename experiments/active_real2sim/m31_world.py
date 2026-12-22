"""Reconstruct one stationary table-supported solid from a public camera pair."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from target_client import decode_camera

CELL = .01
VIEWS = ('top', 'wrist')


def select(log, line, index):
    with log.open() as stream:
        for number, raw in enumerate(stream, 1):
            if line is not None and number != line:
                continue
            reply = json.loads(raw)
            if 'error' in reply:
                continue
            if 'samples' in reply:
                samples = reply['samples']
                if len(samples['top']) <= index or not samples['wrist']:
                    continue
                top = samples['top'][index]
                wrist = min(samples['wrist'], key=lambda p: abs(p['time_s'] - top['time_s']))
            elif all(k in reply for k in VIEWS) and index == 0:
                top, wrist = (reply[k] for k in VIEWS)
            else:
                continue
            if abs(top['time_s'] - wrist['time_s']) <= .01:
                return number, (top, wrist)
    raise ValueError('no paired public frames within 10 ms')


def observations(frame, table):
    rgb, d = decode_camera(frame)
    y, x = np.indices(d.shape)
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(frame['K']).T
    pose = np.asarray(frame['world_T_camera'])
    xyz = (rays * d[..., None]) @ pose[:3, :3].T + pose[:3, 3]
    height = xyz[..., 2] - table
    keep = (d > 0) & (height > .008) & np.isfinite(xyz).all(axis=-1)
    cells = {}
    for point in xyz[keep]:
        key = tuple(np.floor(point[:2] / CELL).astype(int))
        cells.setdefault(key, []).append(point[2] - table)
    return cells


def components(keys):
    remaining = set(keys)
    while remaining:
        stack = [remaining.pop()]
        group = set(stack)
        while stack:
            x, y = stack.pop()
            for k in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
                if k in remaining:
                    remaining.remove(k)
                    group.add(k)
                    stack.append(k)
        yield group


def recover(seed, maps, frames, table):
    """Grow through neighboring measured surface cells with corroborating or occluding depth."""
    levels = [{k: float(np.median(v)) for k, v in cells.items()} for cells in maps]
    surface = float(np.median([level[k] for level in levels for k in seed]))
    accepted = set(seed)
    stack = list(seed)
    cameras = [(np.array(f['world_T_camera']), np.asarray(f['K']), decode_camera(f)[1])
               for f in frames]
    samples = {k: maps[0][k] + maps[1][k] for k in seed}
    while stack:
        x, y = stack.pop()
        for k in ((x+1,y), (x-1,y), (x,y+1), (x,y-1)):
            if k in accepted:
                continue
            for view, level in enumerate(levels):
                h = level.get(k)
                if h is None or abs(h-surface) > .012:
                    continue
                point = np.r_[(np.asarray(k)+.5)*CELL, table+h]
                pose, intrinsics, depth = cameras[1-view]
                local = (point-pose[:3,3]) @ pose[:3,:3]
                if local[2] <= 0:
                    continue
                pixel = intrinsics @ local
                u,v = np.rint(pixel[:2]/pixel[2]).astype(int)
                if (0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]
                        and 0 < depth[v,u] <= local[2]+.012):
                    accepted.add(k)
                    samples[k] = maps[view][k]
                    stack.append(k)
                    break
    return accepted, samples


def row_boxes(group, samples, origin):
    boxes = []
    for y, row in itertools.groupby(sorted(group, key=lambda k: (k[1], k[0])), lambda k: k[1]):
        for _, run in itertools.groupby(enumerate(row), lambda item: item[1][0]-item[0]):
            keys = [k for _, k in run]
            h = float(np.percentile([v for k in keys for v in samples[k]], 75))
            boxes.append([keys[0][0]*CELL-origin[0], y*CELL-origin[1], 0.,
                          (keys[-1][0]+1)*CELL-origin[0], (y+1)*CELL-origin[1], h])
    return boxes


def build(log, out, line=None, index=0, table=0.):
    if index < 0:
        raise ValueError('negative frame index')
    number, frames = select(log, line, index)
    maps = [observations(f, table) for f in frames]
    common = maps[0].keys() & maps[1].keys()
    supported = {k for k in common
                 if max(np.median(m[k]) for m in maps) < .15
                 and abs(np.median(maps[0][k])-np.median(maps[1][k])) <= .012}
    groups = sorted(components(supported), key=lambda g: (-len(g), min(g)))
    if not groups or len(groups[0]) < 6:
        raise ValueError('no jointly visible low tabletop component')
    group = groups[0]
    if len(groups) > 1 and len(groups[1]) >= .8 * len(group):
        raise ValueError('ambiguous tabletop components')
    seed = group
    group, samples = recover(seed, maps, frames, table)
    origin = np.r_[(np.mean(sorted(group), axis=0) + .5) * CELL, table]
    boxes = row_boxes(group, samples, origin)
    result = dict(version='m31-rgbd-2', origin_m=origin.tolist(), boxes_m=boxes,
                  cell_m=CELL, line=number, top_index=index,
                  input_sha256=file_hash(log), time_s={k:f['time_s'] for k,f in zip(VIEWS, frames)},
                  shared_cells=len(seed), intersection_xy_cells=sorted([list(map(int,k)) for k in seed]),
                  recovered_cells=len(group)-len(seed), min_y_m=min(y for x,y in group)*CELL,
                  intersection_min_y_m=min(y for x,y in seed)*CELL, candidate_components=[len(g) for g in groups])
    out.mkdir(parents=True, exist_ok=False)
    baseline = out/'intersection'
    baseline.mkdir()
    export(baseline, dict(result, boxes_m=row_boxes(seed, samples, origin)), frames)
    export(out, result, frames)
    (out/'world.json').write_text(json.dumps(result, indent=2))
    return result


def file_hash(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
        return digest.hexdigest()


def numbers(values):
    return ' '.join(f'{v:.9g}' for v in values)


def export(out, result, frames):
    origin = np.array(result['origin_m'])
    model = ET.Element('mujoco', model='m31')
    world = ET.SubElement(model, 'worldbody')
    ET.SubElement(world, 'light', pos='0 0 1')
    ET.SubElement(world, 'geom', type='plane', size='1 1 .01', pos=numbers([0,0,origin[2]]))
    body = ET.SubElement(world, 'body', name='estimate', pos=numbers(origin))
    ET.SubElement(body, 'freejoint')
    images = [decode_camera(f)[0].copy() for f in frames]
    mesh = []
    faces = [(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]
    for i, box in enumerate(result['boxes_m']):
        lo, hi = np.array(box).reshape(2,3)
        ET.SubElement(body, 'geom', type='box', pos=numbers((lo+hi)/2),
                      size=numbers((hi-lo)/2), rgba='.2 .55 .8 1')
        vertices = np.array(list(itertools.product(*zip(lo, hi))))
        mesh.extend('v '+numbers(v) for v in vertices)
        mesh.extend('f '+' '.join(str(8*i+j+1) for j in face) for face in faces)
        for f, rgb in zip(frames, images):
            pose = np.array(f['world_T_camera'])
            camera = (vertices+origin-pose[:3,3]) @ pose[:3,:3]
            if min(camera[:,2]) <= 0:
                continue
            uv = camera @ np.asarray(f['K']).T
            uv = uv[:,:2]/uv[:,2,None]
            for a in range(8):
                for bit in (1,2,4):
                    b = a ^ bit
                    if a < b:
                        pixels = np.rint(np.linspace(uv[a], uv[b], 64)).astype(int)
                        x,y = pixels.T
                        valid = (x>=0)&(x<rgb.shape[1])&(y>=0)&(y<rgb.shape[0])
                        rgb[y[valid],x[valid]] = [255,0,255]
    for view, rgb in zip(VIEWS, images):
        h,w = rgb.shape[:2]
        (out/f'{view}.ppm').write_bytes(f'P6\n{w} {h}\n255\n'.encode()+rgb.tobytes())
    (out/'solid.obj').write_text('\n'.join(mesh)+'\n')
    ET.ElementTree(model).write(out/'world.xml')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--line', type=int)
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--table', type=float, default=0.)
    args = parser.parse_args()
    try:
        world = build(args.log, args.out, args.line, args.index, args.table)
    except ValueError as exc:
        parser.exit(2, f'build failed: {exc}\n')
    print(world['time_s'], world['shared_cells'], 'shared cells')
