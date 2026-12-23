"""Private post-run comparison of both transcripts and frozen action artifacts."""
import hashlib
import json
from pathlib import Path
import sys

from m24_audit import evaluate
from m36 import verify
from vip_host import encode


def journal(path, state):
    prev = '0'*64
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            digest = row.pop('digest')
            if row['prev'] != prev or hashlib.sha256(encode(row).encode()).hexdigest()!=digest:
                raise ValueError('operator log chain')
            prev = digest
            event, data = row['event'],row['data']
            if event in ('request','reply'):
                yield event,data
            elif event=='update':
                state['updates'].append(data)
            elif event=='tool':
                state['tools'].append(data['tool'])
            elif event in ('versions','preflight','complete','failure','frozen'):
                state[event]=data
    state['digest']=prev


def audit(trace, source):
    state = dict(updates=[],tools=[])
    public = journal(trace,state)
    target_hash = hashlib.sha256()
    frozen = json.loads(trace.with_suffix('.frozen').read_text())
    verify(frozen)
    root = trace.with_suffix('.models')
    def artifact(key):
        if len(key)!=64 or any(c not in 'abcdef0123456789' for c in key):
            raise ValueError('unrecognized artifact')
        raw=(root/key).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=key:
            raise ValueError('changed artifact')
        return json.loads(raw)

    def rows():
        count = 0
        deployed = False
        planned = []
        for line in source:
            target_hash.update(line.encode())
            row=json.loads(line)
            if 'lifecycle' not in row and row['event']!='execution':
                request = row['event']=='request'
                data = json.loads(row['data']) if request else row['data']
                if (row['seq']!=count//2 or request!=(count%2==0) or
                        next(public,None)!=('request' if request else 'reply',data)):
                    raise ValueError('method/target transcript mismatch')
                count+=1
                if request:
                    if data['op']=='deploy':
                        if deployed or artifact(data['world'])!=frozen:
                            raise ValueError('world mismatch')
                        artifact(data['permissions'])
                        artifact(data['tools'])
                        planned = artifact(data['policy'])
                        deployed=True
                    elif data['op']=='trajectory' and deployed:
                        if not planned or planned.pop(0)!=data:
                            raise ValueError('unbound deployment action')
                    elif data['op']=='end_attempt':
                        if planned:
                            raise ValueError('missing frozen action')
                        deployed=False
            yield row
        if next(public,None) is not None or count%2:
            raise ValueError('unpaired request')

    report = evaluate(rows(),2)
    if (not state['preflight']['passed'] or state.get('complete')!='trial' or 'failure' in state
            or state['frozen']!=frozen['sha256'] or state['versions']!=frozen['versions']
            or state['updates']!=frozen['history'] or not report['session_end']
            or len(report['attempts'])!=2 or len(state['tools'])>24):
        raise ValueError('incomplete run')
    return dict(report, target_sha256=target_hash.hexdigest(), trace=state['digest'],
                versions=state['versions'], tools=state['tools'], frozen=state['frozen'])


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]),sys.stdin),allow_nan=False))
