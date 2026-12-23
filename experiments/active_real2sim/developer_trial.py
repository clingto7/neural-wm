"""Fixed development probes and feedback controller, no Agent or evaluator."""
import json
from pathlib import Path
import argparse
import sys
import torch

from m25 import Session
from m31_operator import Reconstruction
from m34 import digest
from m36 import Trial
from m36_worker import run
from geometry_ab import compact
from vip_host import Journal
import visual_push as policy


def explore(s,out):
    builder=Reconstruction(out)
    builder(s.call(dict(op='sense')))
    trial=Trial(s,worker=run,refinement=dict(joint=True,steps=5,solver='impulse',renderer='soft'))
    trial.world=compact(builder.world)
    keys=('com_x','com_y','table_friction','tool_friction')
    hypotheses=[dict(zip(keys,v)) for v in [(0,0,.4,.45),(-.02,.025,.25,.6),(.015,-.03,.58,.3)]]
    trial.invoke('initialize',dict(bounds=dict(zip(keys,[[-.045,.045],[-.06,.05],[.12,.8],[.1,.9]])),
                                   mass=.22,hypotheses=hypotheses,reason='archived starts'))
    for x,y in [(.019,-.032),(.065,.042)]:
        args=dict(x=x,y=y,reason='archived probe')
        s.record('preview',trial.invoke('preview',args))
        trial.invoke('push',args)
    frozen=trial.freeze()
    (out/'model').write_text(json.dumps(frozen,allow_nan=False))
    s.record('frozen',frozen['sha256'])
    return frozen


def execute(s,out,use_initial=False):
    frozen=explore(s,out)
    source='initial' if use_initial else 'models'
    models=frozen[source]
    s.call(dict(op='end_exploration'))
    for i in range(2):
        plan=policy.initial(models,s.call(dict(op='sense'))['top'])
        plan['model_source']=source
        plan['controller']=(out/'controller.py').read_text()
        key=digest(plan)
        (out/key).write_text(json.dumps(plan,sort_keys=True,allow_nan=False))
        s.record('plan',plan)
        s.call(dict(op='deploy',policy=key,world=frozen['sha256'],weights='none',
                    tools='station-v1',permissions='three trajectories and camera',feedback='closed_loop'))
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
    parser.add_argument('--initial',action='store_true',help='Use the pre-fit hypotheses for planning only')
    args=parser.parse_args()
    out=args.out
    out.mkdir()
    (out/'controller.py').write_bytes(Path(policy.__file__).read_bytes())
    with (out/'trace').open('x') as stream:
        s=Session(None,None,sys.stdin,sys.stdout,Journal(stream).write)
        try:
            execute(s,out,args.initial)
        except Exception as e:
            s.record('failure',str(e))
            raise
