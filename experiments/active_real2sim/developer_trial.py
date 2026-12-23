"""Development probes and feedback controller, no Agent or evaluator."""
import json
from pathlib import Path
import argparse
import sys
import torch

from m25 import Session
from m31_operator import Reconstruction
from m34 import digest
from m36 import Trial
from trial_assets import prepare
from vip_host import Journal
import visual_push as policy


def explore(s,out,route,cache,guard,active):
    builder=Reconstruction(out)
    frame=s.call(dict(op='sense'))
    builder(frame)
    world,renderer,worker=prepare(route,builder.world,frame,cache,out)
    s.record('geometry',world)
    segments=[]
    def record_probe(job):
        if guard and job['op']=='advance':
            segments.append(job['lines'])
        return worker(job)
    trial=Trial(s,worker=record_probe,refinement=dict(joint=True,steps=5,solver='impulse',renderer=renderer))
    trial.world=world
    keys=('com_x','com_y','table_friction','tool_friction')
    hypotheses=[dict(zip(keys,v)) for v in [(0,0,.4,.45),(-.02,.025,.25,.6),(.015,-.03,.58,.3)]]
    trial.invoke('initialize',dict(bounds=dict(zip(keys,[[-.045,.045],[-.06,.05],[.12,.8],[.1,.9]])),
                                   mass=.22,hypotheses=hypotheses,reason='archived starts'))
    for x,y in [(.019,-.032),(.065,.042)]:
        reason='archived probe'
        if active and trial.history:
            from gaussian_probe import select
            ranking=select(trial.models,trial.poses,json.loads((out/'visual.json').read_text()),
                           camera=frame['top'] if active=='projected' else None)
            s.record('probe_ranking',ranking)
            x,y=ranking['candidates'][ranking['winner']]['xy']
            reason=('Projected mask separation ' if active=='projected' else 'Gaussian displacement disagreement ')+digest(ranking)
        args=dict(x=x,y=y,reason=reason)
        s.record('preview',trial.invoke('preview',args))
        trial.invoke('push',args)
    frozen=trial.freeze()
    if guard:
        from probe_guard import check_streams
        selected,evidence=check_streams(trial.initial,trial.models,segments)
        frozen.pop('sha256')
        frozen.update(guarded=selected,guard=evidence)
        frozen['sha256']=digest(frozen)
        s.record('guard',evidence)
    (out/'model').write_text(json.dumps(frozen,allow_nan=False))
    s.record('frozen',frozen['sha256'])
    return frozen


def execute(s,out,use_initial=False,route="compact",cache=None,guard=False,lateral=False,active=False):
    frozen=explore(s,out,route,cache,guard,active)
    source='initial' if use_initial else ('guarded' if guard else 'models')
    models=frozen[source]
    s.call(dict(op='end_exploration'))
    for i in range(2):
        plan=policy.initial(models,s.call(dict(op='sense'))['top'])
        if lateral:
            plan['lateral']=policy.lateral(plan,models[0]['world'])
        plan['model_source']=source
        plan['controller']=(out/'controller.py').read_text()
        key=digest(plan)
        (out/key).write_text(json.dumps(plan,sort_keys=True,allow_nan=False))
        s.record('plan',plan)
        permission='four trajectories and camera' if plan.get('lateral') else 'three trajectories and camera'
        s.call(dict(op='deploy',policy=key,world=frozen['sha256'],weights='none',
                    tools='station-v1',permissions=permission,feedback='closed_loop'))
        if plan.get('lateral'):
            if 'phase' in s.call(plan['lateral']):
                return
            current=s.call(dict(op='sense'))['top']
            plan=policy.initial(models,current,previous=plan)
            s.record('replan',plan)
        for command in policy.split(plan):
            if 'phase' in s.call(command):
                return
        action,here=policy.finish(plan,s.call(dict(op='sense'))['top'],models[0]['world'])
        s.record('feedback',dict(**here,action=action))
        if 'phase' in s.call(action):
            return
        s.call(dict(op='sense'))
        s.call(dict(op='end_attempt',reason='stopped'))


if __name__=='__main__':
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument('--guard',action='store_true')
    choice.add_argument('--initial',action='store_true',help='Use the pre-fit hypotheses for planning only')
    parser.add_argument('--route',choices=['compact','gaussian','mesh','mesh-depth'],default='compact')
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--lateral',action='store_true')
    parser.add_argument('--active',nargs='?',const='motion',choices=['motion','projected'],default=False)
    args=parser.parse_args()
    if args.active and args.route!='gaussian':
        parser.error('--active requires --route gaussian')
    out=args.out
    out.mkdir()
    (out/'controller.py').write_bytes(Path(policy.__file__).read_bytes())
    with (out/'trace').open('x') as stream:
        s=Session(None,None,sys.stdin,sys.stdout,Journal(stream).write)
        try:
            execute(s,out,args.initial,args.route,args.cache,args.guard,args.lateral,args.active)
        except Exception as e:
            s.record('failure',str(e))
            raise
