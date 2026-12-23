"""Two-probe method on synchronous public JSONL streams."""
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from m32 import snapshot, update
from m33 import clip_loss, load_clip
from target_client import decode_camera

SCALES = dict(table_friction=.05, tool_friction=.05, com_x=.001, com_y=.001)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def motions(second, center):
    x, y = center
    start, end = (([-.16, y], [x, y]) if second else ([x, -.16], [x, y-.02]))
    def path(*points):
        return dict(op='trajectory', level='L1', waypoints=[
            dict(steps=n, target=p) for n, p in points])
    return [path((1800 if second else 600, [*start, .19]), (1350, [*start, .029])),
            path((1450, [*end, .029]), (1400, [*end, .19]),
                 (1800 if second else 1200, [0., -.16, .19]))]


def interact(initial, replies, requests=None):
    """requests=None verifies the fixed probe_stream continuous capture."""
    if initial['version'] != 'm32-1':
        raise ValueError('expected M32')
    model = snapshot(initial['world'], initial['belief'])
    names = model['belief']['opened']
    if not names or set(names)-SCALES.keys():
        raise ValueError('open planar friction or planar CoM')
    initial = model
    pose = np.eye(3)
    pose[:2, 2] = initial['world']['origin_m'][:2]
    history = []
    sha = hashlib.sha256()

    def call(command):
        record['commands'].append(command)
        if requests is not None:
            print(json.dumps(command), file=requests, flush=True)
        line = replies.readline()
        sha.update(line.encode())
        reply = json.loads(line)
        if not isinstance(reply, dict):
            raise ValueError('invalid station reply')
        if reply.get('ok') is False or 'error' in reply:
            raise ValueError('station rejected command')
        if command['op'] == 'sense':
            if not all(isinstance(reply.get(k), dict) for k in ('encoder', 'top')):
                raise ValueError('incomplete sense packet')
        elif not isinstance(reply.get('samples'), dict):
            raise ValueError('missing trajectory samples')
        return line

    for second in (False, True):
        started = time.monotonic()
        center = np.clip(pose[:2, 2], -.09, .09).tolist()
        reason = 'bounded estimated geometry origin'
        if requests is None:
            center = [.015, .065] if second else [0., 0.]
            reason = 'fixed recorded probe_stream continuous'
        record = dict(before=model, start_pose=pose.tolist(), reason=reason,
                      aim_xy_m=center, commands=[])
        history.append(record)
        try:
            if not second:
                sense = call(dict(op='sense'))
            lines = [sense]
            for command in motions(second, center):
                lines.append(call(command))
            sense = call(dict(op='sense'))
            lines.append(sense)
            model, pose, info = calibrate(model, pose, lines)
            record.update(info)
        except (ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as err:
            record.update(status='invalid', error=str(err))
        record.update(after=model, end_pose=pose.tolist(), wall_s=time.monotonic()-started,
                      requested_steps=sum(w['steps'] for c in record['commands']
                                          for w in c.get('waypoints', [])))
        if record['status'] == 'invalid':
            break
    return dict(version='m34-1', initial=initial, final=model, history=history,
                public_sha256=sha.hexdigest(), model_sha256=digest(model))


def stitch(first, second):
    """Continue one 100 Hz rollout, counting the common sense packet only once."""
    if abs(first['times'][-1]-second['times'][0])>1e-6 or not np.allclose(
            first['tcp'][-1],second['tcp'][0],atol=.002,rtol=0):
        raise ValueError("discontinuous probe boundary")
    out = dict(frames=first['frames']+second['frames'][1:])
    for name in ('times','tcp','indices','frame_ids'):
        offset = first[name][-1] if name in ('indices','frame_ids') else 0
        out[name] = np.concatenate((first[name],second[name][1:]+offset))
    return out


def visible_clip(clip, missing):
    """Allow one bracketed missing observation, never truncate measured motion."""
    if not missing:
        return clip
    if len(missing)!=1 or not 0<missing[0]<len(clip['frames'])-1:
        raise ValueError('no visible foreground')
    i=missing[0]
    return dict(clip,frames=clip['frames'][:i]+clip['frames'][i+1:],
                **{k:np.delete(clip[k],i) for k in ('times','indices','frame_ids')})


def calibrate(model, pose, lines, *, refinement=None, previous=None):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/'segment.jsonl'
        path.write_text(''.join(line.rstrip('\n')+'\n' for line in lines))
        clip = load_clip(path)
    sense_times = [json.loads(lines[i])['encoder']['time_s'] for i in (0, -1)]
    if not np.allclose(clip['times'][[0,-1]], sense_times, rtol=0, atol=.005001):
        raise ValueError('segment endpoints inconsistent with acquisition clock')
    if previous:
        if not refinement or not refinement.get('joint'):
            raise ValueError("previous sweep requires joint refinement")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'previous.jsonl'
            path.write_text(''.join(previous))
            clip = stitch(load_clip(path),clip)
        pose = np.eye(3)
        pose[:2,2] = model['world']['origin_m'][:2]
    # Express both sensors in the preceding final geometry frame. This
    # preserves the oriented boxes and local CoM without re-boxing them.
    rotation, origin = pose[:2, :2], pose[:2, 2]
    clip['tcp'][:, :2] = (clip['tcp'][:, :2]-origin) @ rotation
    if not np.isfinite(clip['tcp']).all():
        raise ValueError('invalid encoder')
    world = dict(model['world'], origin_m=[0., 0., model['world']['origin_m'][2]])
    missing=[]
    for index,frame in enumerate(clip['frames']):
        camera = np.array(frame['world_T_camera'], dtype=float)
        camera[:2, 3] = rotation.T @ (camera[:2, 3]-origin)
        camera[:2, :3] = rotation.T @ camera[:2, :3]
        frame['world_T_camera'] = camera.tolist()
        _, depth = decode_camera(frame)
        v, u = np.indices(depth.shape)
        rays = np.stack((u,v,np.ones_like(u)), -1) @ np.linalg.inv(frame['K']).T
        height = camera[2,3] + (rays @ camera[2,:3])*depth - world['origin_m'][2]
        ceiling = max(box[5] for box in world['boxes_m'])+.012
        if not np.any((depth>0) & (height>.008) & (height<=ceiling)):
            if not refinement or refinement.get('renderer')!='splat':
                raise ValueError('no visible foreground')
            missing.append(index)
    omitted=[dict(frame=int(clip['frame_ids'][i]),time_s=float(clip['times'][i])) for i in missing]
    clip=visible_clip(clip,missing)
    import torch
    torch.set_num_threads(1)
    belief = model['belief']
    fit_info = None
    if refinement:
        from visual_refine import fit
        candidate, chosen, fit_info = fit(world, belief, clip, **{k:v for k,v in refinement.items() if k!='joint'})
        before = fit_info['history'][0]['objective']
        accepted = fit_info['selected_step'] != 0
        after = fit_info['history'][fit_info['selected_step']]['objective']
    else:
        values = belief['values']
        active = {n:torch.tensor(values[n], dtype=torch.float64, requires_grad=True)
                  for n in belief['opened']}
        loss, transforms = clip_loss(world, clip, dict(values, **active))
        gradients = torch.autograd.grad(loss, tuple(active.values()))
        before = float(loss.detach())
        if not np.isfinite(before):
            raise ValueError('nonfinite loss')
        changes = {}
        for (name, _), gradient in zip(active.items(), gradients):
            g = float(gradient)
            if not np.isfinite(g):
                raise ValueError('nonfinite gradient')
            changes[name] = float(np.clip(values[name]-SCALES[name]*np.tanh(g*SCALES[name]),
                                          *belief['bounds'][name]))
        candidate = update(belief, changes)
        with torch.no_grad():
            after, proposed = clip_loss(world, clip, candidate['values'])
        accepted = float(after) < before-1e-10
        chosen = proposed if accepted else transforms.detach()
    end = pose @ chosen[-1].numpy()
    if not np.isfinite(end).all():
        raise ValueError('invalid predicted pose')
    info = dict(status='updated' if accepted else 'weak', before_loss=before,
                selected_loss=float(after) if accepted else before,
                segment_sha256=hashlib.sha256(''.join(lines).encode()).hexdigest(),
                frames=clip['frame_ids'].tolist(), times_s=clip['times'].tolist(),
                encoder_indices=clip['indices'].tolist(), torch=str(torch.__version__))
    if fit_info:
        if omitted:
            fit_info['omitted_foreground']=omitted
        if previous:
            fit_info["previous_sha256"] = hashlib.sha256(''.join(previous).encode()).hexdigest()
        info["fit"] = fit_info
    return snapshot(model['world'], candidate if accepted else belief), end, info
