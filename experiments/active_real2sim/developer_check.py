"""Offline developer controls. Check the client log against local artifacts and station summary."""
import json
from pathlib import Path
import sys
from acceptance_check import journal
from m34 import digest
from m36 import verify


def check(path):
    report=json.loads((path/'evaluation').read_text())
    model=json.loads((path/'model').read_text())
    verify(model)
    if 'guarded' in model:
        expected=[new if flag['keep'] else old for new,old,flag in
                  zip(model['models'],model['initial'],model['guard'])]
        if len(expected)!=len(model['models']) or expected!=model['guarded']:
            raise ValueError('inconsistent guard')
    if 'visual_sha256' in model['models'][0]['world']:
        key=digest(json.loads((path/'visual.json').read_text()))
        if any(m['world']['visual_sha256']!=key for m in model['models']):
            raise ValueError('visual artifact mismatch')
    if not report['session_end'] or len(report['attempts'])!=2:
        raise ValueError('incomplete run')
    state=dict(updates=[],tools=[])
    requests=[]
    commands=[]
    plans=[]
    captures=[]
    deployed=False
    for event,data in journal(path/'trace',state):
        if event=='reply':
            if len(requests)==0 or requests[-1]!='sense':
                continue
            if len(plans)==len(captures) and not deployed and 'frozen' in state:
                captures.append(digest(data))
            continue
        op=data['op']
        requests.append(op)
        if op=='deploy':
            binding=report['attempts'][len(plans)]['binding']
            if data!=dict(op='deploy',**binding) or binding['world']!=model['sha256']:
                raise ValueError('wrong deployment')
            key=binding['policy']
            if len(key)!=64 or any(c not in 'abcdef0123456789' for c in key):
                raise ValueError('invalid plan id')
            plan=json.loads((path/key).read_text())
            if digest(plan)!=key or plan['controller']!=(path/'controller.py').read_text():
                raise ValueError('policy mismatch')
            plans.append(plan)
            commands.append([])
            deployed=True
        elif op=='end_attempt':
            deployed=False
        elif deployed and op=='trajectory':
            commands[-1].append(data)
    if (requests!=[r['op'] for r in report['requests']] or state['frozen']!=model['sha256']
            or model['history']!=state['updates'] or len(captures)!=2 or list(map(len,commands))!=[3+bool(p.get('lateral')) for p in plans]):
        raise ValueError('missing or inconsistent evidence')
    for plan,actions in zip(plans,commands):
        if plan.get('lateral') and actions[0]!=plan['lateral']:
            raise ValueError('lateral action mismatch')
    return dict(seed=report['session']['seed'],captures=captures,commands=commands,plans=plans,
                starts=digest(model['initial']),fitted=digest(model['models']),log=state['digest'],
                scores=[a['score'] for a in report['attempts']])


def pair(fitted,initial):
    a,b=check(fitted),check(initial)
    if any(a[k]!=b[k] for k in ('seed','captures','starts','fitted')):
        raise ValueError('control conditions differ')
    for x,y in zip(a['plans'],b['plans']):
        if (x.get('model_source','models') not in ('models','guarded') or y['model_source']!='initial'
                or x['controller']!=y['controller']):
            raise ValueError('mismatched method')
    return dict(seed=a['seed'],initial=b['scores'],fitted=a['scores'],logs=[a['log'],b['log']],
                changed=[x!=y for x,y in zip(a['commands'],b['commands'])])


if __name__=='__main__':
    print(json.dumps(pair(*map(Path,sys.argv[1:])),allow_nan=False))
