"""Private offline replay. The estimator never receives these paths or scores."""
import argparse
import json
from pathlib import Path
import torch

from gaussian_eval import held
from gaussian_probe import select
from m31_world import file_hash
from m33 import load_clip
from m34 import digest
from m36_score import predict
from paired_fit import export
import visual_push


def read(path):
    return json.loads(path.read_text())


def rank(path):
    # The archived first update predates the new color fit. Use it unchanged
    # to isolate the choice of ranking rule.
    saved=read(path/'model')
    first=saved['history'][0]['result']
    with (path/'trace').open() as stream:
        camera=next(r['data']['top'] for r in map(json.loads,stream) if r['event']=='reply')
    return {k:select(models,first['poses'],read(path/'visual.json'),camera=camera)
            for k,models in [('prior',saved['initial']),('first',first['models'])]}


def starts(path):
    frames=[]
    with (path/'trace').open() as stream:
        for record in map(json.loads,stream):
            event,d=record['event'],record['data']
            if event=='reply' and 'top' in d:
                latest=d['top']
            if event=='request' and d['op']=='deploy':
                frames.append(latest)
    if len(frames)!=2:
        raise ValueError('incomplete deployment captures')
    return frames


def evaluate(root,path,seed):
    trained=read(path)
    fixed=root/f'fixed{seed}'
    if digest(export(fixed/'trace'))!=trained['source']:
        raise ValueError('changed training inputs')
    world=trained['world']
    models={'initial':dict(world=world,belief=trained['arms']['raw']['initial'])}
    for key,arm in trained['arms'].items():
        if arm['initial']['values']!=models['initial']['belief']['values']:
            raise ValueError('unpaired starts')
        if arm['visual']!=digest(read(fixed/'visual.json') if key=='raw' else trained['cloud']):
            raise ValueError('wrong cloud')
        models[key]=dict(world=world,belief=arm['final'])
    result=dict(model=file_hash(path),held={},plans=[])
    for side in ('left','right'):
        folder=root/f'{side}{seed}'
        log=folder/'public.jsonl'
        manifest=read(folder/'requests')
        with log.open() as stream:
            start=json.loads(next(stream))
        if (manifest['requests']!=held(side) or manifest['seed']!=seed or
            digest([start['top'],start['wrist']])!=world['pair_sha256']):
            raise ValueError('unmatched holdout')
        clip=load_clip(log)
        result['held'][side]=dict(sha256=file_hash(log),frames=clip['frame_ids'].tolist(),
            scores={k:predict(m,[m],clip,solver='impulse')['single'] for k,m in models.items()})
    for frame in starts(fixed):
        result['plans'].append(dict(camera=digest(frame),options={
            k:visual_push.initial([m],frame)['selected'] for k,m in models.items()}))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('seed',type=int)
    p.add_argument('--model',type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    with torch.no_grad():
        output=(evaluate(args.root,args.model,args.seed) if args.model else
                rank(args.root/f'fixed{args.seed}'))
    print(json.dumps(output,allow_nan=False))
