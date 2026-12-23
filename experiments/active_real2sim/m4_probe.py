"""Public M4 exploration client. No access to evaluator, seeds or reference assets."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from gaussian_probe import projected_mask, separation
from geometry_ab import compact
from m31_world import build, select, file_hash
from m32 import initialize, snapshot
from m33 import load_clip
from m34 import motions, stitch
from m4_fit import fit, metadata
from m4_replay import motion, planar
from m4_sensitivity import KEYS
from m4_world import export, World
from public_asset import gaussians


def save(path, data):
    path.write_text(json.dumps(data, allow_nan=False))


def starts(world):
    for p in [(0,0,.4,.45),(-.02,.025,.25,.6),(.015,-.03,.58,.3)]:
        yield snapshot(world,initialize(world,mass=.22,opened=KEYS,
                       values=dict(zip(KEYS,p)),
                       bounds=dict(zip(KEYS,[[-.045,.045],[-.06,.05],[.12,.8],[.1,.9]]))))


def sweep(client, commands, path):
    with path.open('x') as stream:
        for req in [dict(op='sense'), *commands, dict(op='sense')]:
            reply = client.call(**req)
            print(json.dumps(reply,allow_nan=False),file=stream)
            if 'error' in reply or 'phase' in reply:
                raise RuntimeError('station rejected or interrupted sweep')
    return load_clip(path)


def refine(models, clip, out, steps):
    updated, poses = [], []
    for index, saved in enumerate(models):
        t = perf_counter()
        result, history, replay = fit(saved,clip,steps)
        p = [result['belief']['values'][k] for k in KEYS]
        q = replay.predict(np.array(p),motion(clip['tcp'],replay.dt))
        poses.append(planar(np.asarray(q)[-1:])[0])
        updated.append(result)
        save(out/f'fit{index}.json',dict(history=history, final_xy_yaw=poses[-1].tolist(),
                                         belief=result['belief'], seconds=perf_counter()-t))
    return updated, np.stack(poses)


def forecast(worlds, pose, joints, camera, commands, remaining):
    masks, times, states = [], [], []
    for w in worlds:
        w.reset(pose, joints)
        for cmd in commands:
            if not w.execute(cmd, settle=True).get('ok'):
                return dict(reason='duration or safety limit')
        d = w.data
        times.append(float(d.time))
        if d.time > remaining:
            return dict(reason='insufficient budget')
        box = d.body('estimate')
        points = np.asarray(w.saved['world']['splats'])[:,:3]
        xyz = points @ box.xmat.reshape(3,3).T + box.xpos
        if not np.isfinite(xyz).all() or xyz[:,2].min() < -.01:
            return dict(reason='off table')
        masks.append(projected_mask(xyz, camera))
        states.append(d.qpos[7:].tolist())
    distance = separation(masks)
    if distance is None:
        return dict(reason='outside camera')
    return dict(distance=distance, duration_s=times, end=states,
                utility=distance/max(times))


def choose(models, poses, frame, panda, out, remaining, fixed=False):
    origin = poses[:,:2].mean(0)
    direction = np.exp(1j*poses[:,2]).mean()
    if abs(direction) < 1e-6:
        raise ValueError('ambiguous orientation')
    pose = [*origin, np.angle(direction)]
    worlds = []
    candidates = []
    try:
        for i,saved in enumerate(models):
            root = out/f'estimate{i}'
            export(saved,panda,root)
            worlds.append(World(root, budget_s=remaining))
        for y in (.042,-.010,.010,.025,.055,.070,.090):
            commands = motions(True,[.065,y])
            try:
                row = forecast(worlds, pose, frame['encoder']['joint_rad'], frame['top'],
                               commands, remaining)
            except (ValueError,RuntimeError) as exc:
                row = dict(reason=str(exc))
            candidates.append(dict(y_m=y,**row))
    finally:
        for w in worlds:
            w.close()
    safe = [c for c in candidates if c.get('utility',0)>0]
    winner = max(safe,key=lambda c:c['utility']) if safe else None
    if fixed:
        winner = next((c for c in safe if c['y_m'] == .042), None)
        if winner is None:
            raise RuntimeError("fixed control unavailable")
    save(out/'choice.json', dict(start=pose, fixed=fixed, remaining_s=remaining, candidates=candidates,
                                  selected=winner))
    return winner


def explore(client, panda, out, steps=2, budget=16., fixed=False):
    first = out/'first.jsonl'
    clip = sweep(client,motions(False,[.019,-.032]),first)
    world = compact(build(first,out/'geometry',line=1))
    world['splats'] = gaussians(select(first,1,0)[1],world)[0]
    inputs = [metadata(first,clip)]
    rows = out/'one'
    rows.mkdir()
    models, poses = refine(starts(world),clip,rows,steps)
    frame = client.call('sense')
    winner = choose(models,poses,frame,panda,rows,budget-frame['encoder']['time_s'],fixed)
    if winner:
        second = out/'second.jsonl'
        extra = sweep(client,motions(True,[.065,winner['y_m']]),second)
        inputs.append(metadata(second,extra))
        clip = stitch(clip,extra)
        rows = out/'joint'
        rows.mkdir()
        models, poses = refine(models,clip,rows,steps)
    dest = out/'frozen.json'
    save(dest,dict(inputs=inputs,world=world,beliefs=[s['belief'] for s in models],
                   poses=poses.tolist(),stop='probe limit' if winner else 'no useful safe forecast'))
    reply = client.call('end_exploration',snapshot_sha256=file_hash(dest))
    if reply.get('phase')!='development':
        raise RuntimeError('missing task reveal')
    save(out/'brief.json',reply)
    return models
