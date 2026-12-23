"""Private post-run comparison. Never imported by the active controller."""
import argparse
import json
from pathlib import Path
import subprocess
import torch
import numpy as np

from developer_check import check
from gaussian_probe import select
from m31_world import file_hash
from m33 import load_clip
from m34 import digest, motions
from m36_score import predict
from probe_stream import commands


def held(side):
    sweep=list(commands('held'))
    if side=='right':
        for w in [*sweep[1]['waypoints'],sweep[2]['waypoints'][0],sweep[2]['waypoints'][1]]:
            w['target'][0]=.014
    elif side!='left':
        raise ValueError('unknown sweep')
    return sweep


def capture(root,seed,side):
    root.mkdir()
    ssh=['ssh','-o','ClearAllForwardings=yes','radar']
    base='cd ~/ws/neural-wm-runs/active-real2sim && '
    directory=subprocess.check_output(ssh+[base+'mktemp -d eval.XXXXXX'],text=True).strip()
    requests=held(side)
    (root/'requests').write_text(json.dumps(dict(seed=seed,side=side,directory=directory,requests=requests)))
    station=(base+'cd code/experiments/active_real2sim && MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 '
             'OMP_NUM_THREADS=1 taskset -c 2-3 ~/ws/.venvs/mesh/bin/python -Bu m24_life_demo.py '
             'serve --protocol main --task pose --panda ~/ws/asid/env/robot/inverse_kinematics/franka/panda.xml '
             f'--audit ../../../{directory}/audit.jsonl --profile B --seed {int(seed)} --budget-s 16')
    with (root/'public.jsonl').open('x') as out:
        subprocess.run(ssh+[station],input=''.join(json.dumps(x)+'\n' for x in requests),
                       text=True,stdout=out,check=True)
    load_clip(root/'public.jsonl')


def top_camera(path):
    with (path/'trace').open() as stream:
        return next(r['data']['top'] for r in map(json.loads,stream) if r['event']=='reply')


def review(path,active,projected=False):
    data=check(path)
    frozen=json.loads((path/'model').read_text())
    first=frozen['history'][0]['result']
    second=frozen['history'][1]['result']['diagnostics']['decision']
    rank=select(first['models'],first['poses'],json.loads((path/'visual.json').read_text()),
                camera=top_camera(path) if projected else None)
    chosen=rank['winner'] if active else 0
    expected=motions(True,rank['candidates'][chosen]['xy'])
    if second['command']!=expected:
        raise ValueError('selected action mismatch')
    recorded=None
    prefix=[]
    moves=[]
    with (path/'trace').open() as stream:
        for record in map(json.loads,stream):
            event,d=record['event'],record['data']
            if event=='request' and d['op']=='end_exploration':
                break
            if event=='probe_ranking':
                if recorded is not None or len(moves)!=2:
                    raise ValueError('ranking outside selection window')
                recorded=d
            if event=='request' and d['op']=='trajectory':
                moves.append(d)
            if event in ('reply','request') and len(moves)<=2:
                prefix.append(digest(d))
    if moves[2:]!=expected or (active and (recorded!=rank or
            second['reason']!=('Projected mask separation ' if projected else 'Gaussian displacement disagreement ')+digest(rank))):
        raise ValueError('unverified probe')
    return frozen,dict(seed=data['seed'],captures=data['captures'],starts=data['starts'],
        scores=data['scores'],commands=digest(data['commands']),prefix=digest(prefix),
        controller=digest([s['controller'] for s in data['plans']]),ranking=rank,selected=chosen)


@torch.no_grad()
def evaluate(fixed,active,root):
    projected=json.loads((active/'run.json').read_text()).get('active')=='projected'
    models,details=zip(review(fixed,False,projected),review(active,True,projected))
    for k in ('seed','captures','starts','prefix','controller'):
        if details[0][k]!=details[1][k]:
            raise ValueError('unmatched '+k)
    # CUDA reductions can vary at round-off level. Keep hashes per run,
    # check inputs exactly and require agreement of the two first fits.
    first=[m['history'][0]['result'] for m in models]
    def features(r):
        return [v for m in r['models'] for _,v in sorted(m['belief']['values'].items())]
    for f in (features,lambda r:r['poses']):
        np.testing.assert_allclose(f(first[0]),f(first[1]),rtol=0,atol=1e-8)
    ranks=[d['ranking'] for d in details]
    if ranks[0]['winner']!=ranks[1]['winner']:
        raise ValueError('unstable candidate ordering')
    np.testing.assert_allclose(*[[c['score_m'] for c in r['candidates']] for r in ranks],
                               rtol=0,atol=1e-8)
    seed=details[0]['seed']
    scores={}
    for side in ('left','right'):
        folder=root/f'{side}{seed}'
        log=folder/'public.jsonl'
        manifest=json.loads((folder/'requests').read_text())
        if manifest['requests']!=held(side) or manifest['seed']!=seed:
            raise ValueError('held motion mismatch')
        with log.open() as f:
            start=json.loads(next(f))
        if digest([start['top'],start['wrist']])!=models[0]['initial'][0]['world']['pair_sha256']:
            raise ValueError('unmatched held start')
        clip=load_clip(log)
        groups=[models[0]['initial'],models[0]['history'][0]['result']['models'],
                models[0]['models'],models[1]['models']]
        scores[side]=dict(sha256=file_hash(log),frames=clip['frame_ids'].tolist(),
            **{name:predict(group[0],group,clip,solver='impulse')['multi']
               for name,group in zip(('initial','first','fixed','active'),groups)})
    # Counterfactual ranking only. Keep the same observed post-push pose
    # and point cloud, replace fitted dynamics with pre-interaction beliefs.
    prior=select(models[1]['initial'],first[1]['poses'],json.loads((active/'visual.json').read_text()),
                 camera=top_camera(active) if projected else None)
    return dict(fixed=details[0],active=details[1],scores=scores,prior_ranking=prior)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--capture',type=int)
    p.add_argument('--fixed',type=Path)
    p.add_argument('--active',type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.capture is not None:
        for name in ('left','right'):
            capture(args.root/f'{name}{args.capture}',args.capture,name)
    else:
        print(json.dumps(evaluate(args.fixed,args.active,args.root),allow_nan=False))
