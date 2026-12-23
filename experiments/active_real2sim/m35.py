"""Public multi-start probe diagnostics for the M34 bridge."""
import json
from itertools import combinations

import numpy as np

import m34

GRID_M = .004


def _path(commands, interval=50):
    if len(commands) != 2 or any(c['op'] != 'trajectory' or c['level'] != 'L1'
                                 for c in commands):
        raise ValueError('expected two M34 L1 trajectories')
    current = np.array([0., -.16, .19])
    path = [current]
    for command in commands:
        for waypoint in command['waypoints']:
            target = np.asarray(waypoint['target'], dtype=float)
            ticks = int(np.ceil(waypoint['steps'] / interval))
            if ticks < 1 or target.shape != (3,) or not np.isfinite(target).all():
                raise ValueError('invalid waypoint')
            path.extend(np.linspace(current, target, ticks + 1)[1:])
            current = target
    return np.array(path)


def _masks(model, pose, path, *, impulse=False):
    if impulse:
        from inertial import rollout
        from m33 import rotation
        import torch
        local = path.copy()
        local[:,:2] = (local[:,:2]-pose[:2,2]) @ pose[:2,:2]
        with torch.no_grad():
            states = rollout(torch.tensor(model["world"]["boxes_m"],dtype=torch.float64),
                             torch.tensor([0.,0.,model["world"]["origin_m"][2]],dtype=torch.float64),
                             torch.from_numpy(local),model["belief"]["values"])

    boxes = np.asarray(model['world']['boxes_m'])
    values = model['belief']['values']
    xy = pose[:2, 2].copy()
    rot = pose[:2, :2].copy()
    com = np.array([values['com_x'], values['com_y']])
    radius2 = np.sum((boxes[:, 3:5].max(0) - boxes[:, :2].min(0))**2) / 12
    extent = np.max(np.abs(boxes[:, [0, 1, 3, 4]])) * 2
    offsets = np.arange(-np.ceil(extent/GRID_M), np.ceil(extent/GRID_M)+1, dtype=int)
    grid = np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    for i, p in enumerate(path):
        if impulse:
            if i%5 and i+1!=len(path):
                continue
            shift,angle = states[i]
            xy = pose[:2,2]+pose[:2,:2]@shift.numpy()
            rot = pose[:2,:2]@rotation(angle).numpy()
        cells = grid + np.rint(xy/GRID_M).astype(int)
        local = np.einsum('ij,jk->ik', cells*GRID_M - xy, rot)
        mask = np.zeros(len(local), dtype=bool)
        for box in boxes:
            mask |= ((local >= box[:2]) & (local <= box[3:5])).all(axis=1)
        yield set(map(tuple, cells[mask]))
        if impulse:
            continue
        if i+1 == len(path):
            break
        tool = (p[:2]-xy) @ rot
        z = p[2]-model['world']['origin_m'][2]
        eligible = boxes[(boxes[:, 2]-.024 <= z) & (z <= boxes[:, 5]+.024)]
        if not len(eligible):
            continue
        outside = tool - np.clip(tool, eligible[:, :2], eligible[:, 3:5])
        distances = np.linalg.norm(outside, axis=1)
        nearest = np.argmin(distances)
        if distances[nearest] > .012:
            continue
        delta = (path[i+1, :2]-p[:2]) @ rot
        normal = -outside[nearest]/max(distances[nearest], 1e-12)
        along = normal @ delta
        grip = values['tool_friction']/(1+values['tool_friction'])
        drive = (normal*max(0., along) + grip*(delta-normal*along))/(1+values['table_friction'])
        arm = tool-com
        turn = (arm[0]*drive[1]-arm[1]*drive[0])/(radius2+arm@arm)
        c, s = np.cos(turn), np.sin(turn)
        next_rot = rot @ np.array([[c, -s], [s, c]])
        xy = xy + rot @ (com+drive) - next_rot @ com
        rot = next_rot


def compare(models, poses, commands, *, impulse=False):
    if len(models) < 2 or len(models) != len(poses):
        raise ValueError('expected corresponding models and poses for at least two starts')
    path = _path(commands, 10 if impulse else 50)
    peak = 0
    peak_frame = 0
    for i, masks in enumerate(zip(*(_masks(m, p, path, impulse=impulse) for m, p in zip(models, poses)))):
        difference = max(len(a ^ b) for a, b in combinations(masks, 2))
        if difference > peak:
            peak, peak_frame = difference, i
    return dict(peak_mask_xor_cells=peak, peak_frame=peak_frame, grid_m=GRID_M,
                samples=i+1, commands_sha256=m34.digest(commands))


def advance(models, poses, lines, decision, *, refinement=None, previous=None):
    """Update every ordered start on one public segment. See M35.md for the schema."""
    from m32 import snapshot, update

    if len(lines) != 4 or any(not isinstance(s, str) or not s.endswith('\n') for s in lines):
        raise ValueError('expected four newline-terminated public replies')
    if not decision.get('reason') or 'previous_diagnostic_digest' not in decision:
        raise ValueError('decision requires reason and previous_diagnostic_digest')
    decision = json.loads(json.dumps(decision, allow_nan=False))
    divergence = compare(models, poses, decision['command'], impulse=bool(refinement))
    branches, fitted, ends = [], [], []
    for model, pose in zip(models, poses):
        selected, end, info = m34.calibrate(model, pose, lines, **({"refinement": refinement, "previous": previous} if refinement else {}))
        belief = model['belief']
        slopes = info["fit"]["history"][0]["gradient"] if refinement else {}
        for name in ([] if refinement else belief['opened']):
            value = belief['values'][name]
            lo, hi = belief['bounds'][name]
            step = m34.SCALES[name]*.001
            offset = min(step, hi-value) if hi-value >= value-lo else -min(step, value-lo)
            if not offset:
                slopes[name] = None
                continue
            probe = snapshot(model['world'], update(belief, {name: value+offset}))
            _, _, nearby = m34.calibrate(probe, pose, lines)
            slopes[name] = (nearby['before_loss']-info['before_loss'])/offset
        fitted.append(selected)
        ends.append(end)
        branches.append(dict(status=info['status'], bounds=belief['bounds'],
                             before=belief['values'], after=selected['belief']['values'],
                             residuals=dict(before=info['before_loss'], selected=info['selected_loss']),
                             sensitivity=slopes))
        if refinement:
            branches[-1]["fit"] = info["fit"]
    evidence = {k: info[k] for k in ('frames', 'times_s', 'encoder_indices', 'segment_sha256', 'torch')}
    diagnostics = dict(version='m35-1', decision=decision, public_predicted_divergence=divergence,
                       evidence=evidence, branches=branches)
    json.dumps(diagnostics, allow_nan=False)
    return fitted, ends, diagnostics


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    from m32 import initialize, snapshot

    parser = argparse.ArgumentParser(description='Compare a proposed probe or replay its public segment')
    parser.add_argument('--segment', type=Path, help='four public M34 JSONL replies for the first probe')
    parser.add_argument('--world', type=Path, help='registered M31 world.json')
    args = parser.parse_args()
    world = json.loads(args.world.read_text()) if args.world else dict(
        version='m31-rgbd-2', origin_m=[0., 0., 0.], boxes_m=[[-.04,-.04,0.,.04,.04,.04]])
    models = [snapshot(world, initialize(world, mass=.2, opened=['table_friction'],
                       values={'table_friction': mu})) for mu in (.1, 2.)]
    pose = np.eye(3)
    pose[:2, 2] = world['origin_m'][:2]
    poses = [pose.copy() for model in models]
    commands = m34.motions(False, [0., 0.])
    proposal = compare(models, poses, commands)
    if args.segment:
        decision = dict(command=commands, reason='replay fixed first probe',
                        previous_diagnostic_digest=m34.digest(proposal))
        _, _, proposal = advance(models, poses, args.segment.read_text().splitlines(True), decision)
    print(json.dumps(proposal, allow_nan=False))
