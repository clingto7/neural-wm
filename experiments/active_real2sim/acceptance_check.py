"""Private post-run comparison of both transcripts and frozen action artifacts."""
import hashlib
import json
from pathlib import Path
import sys

from acceptance import commands, INSTRUCTIONS
from m34 import digest, motions
from m25 import unique_fields
from m24_audit import evaluate
from m36 import verify, prompt
from vip_host import encode


def journal(path, state):
    prev = '0'*64
    with path.open() as stream:
        for line in stream:
            row = json.loads(line, object_pairs_hook=unique_fields)
            digest = row.pop('digest')
            if row['prev'] != prev or hashlib.sha256(encode(row).encode()).hexdigest()!=digest:
                raise ValueError('operator log chain')
            prev = digest
            event, data = row['event'],row['data']
            if 'protocol' in state:
                state['protocol'].observe(event, data)
            if event in ('request','reply'):
                yield event,data
            elif event=='update':
                state['updates'].append(data)
            elif event=='tool':
                state['tools'].append(data['tool'])
            elif event in ('versions','preflight','complete','failure','frozen'):
                state[event]=data
    state['digest']=prev


def check_samples(samples, batch):
    fields = dict(encoder={'time_s','joint_rad','world_T_tcp'},
                  top={'time_s','rgb','depth_m','K','world_T_camera'})
    fields['wrist'] = fields['top']
    if set(samples) != set(fields):
        raise ValueError('unexpected sensor channel')
    for key, packet in samples.items():
        for frame in packet if batch else [packet]:
            if set(frame) != fields[key] or (key != 'encoder' and any(
                    set(frame[k]) != {'shape','dtype','data'} for k in ('rgb','depth_m'))):
                raise ValueError('unexpected sensor field')


class Protocol:
    """Check the ordered operator events against the integrated trial contract."""
    def __init__(self, frozen):
        self.frozen = frozen
        self.pending = ['preflight','versions','instructions']
        self.phase = 'blind'
        self.calls = set()
        self.thread = self.plan = self.preview = self.previous = None
        self.probes = self.attempts = 0
        self.initialized = self.reconstructed = False
        self.bindings = []

    def tool(self, data):
        thread = (data['threadId'], data['turnId'])
        self.thread = self.thread or thread
        if (thread != self.thread or data.get('namespace') is not None
                or data['callId'] in self.calls or len(self.calls) >= 24):
            raise ValueError('invalid tool context')
        self.calls.add(data['callId'])
        name, args = data['tool'], data['arguments']
        self.name = name
        sense = dict(op='sense')
        if self.phase == 'blind':
            if name == 'view':
                return [sense]
            if name == 'reconstruct' and not self.reconstructed:
                return [sense,'estimate']
            if name == 'initialize' and self.reconstructed and not self.initialized:
                self.initialized = True
                return ['initialize']
            if name in ('preview','push') and self.initialized and self.probes < 2:
                self.action = motions(bool(self.probes), [args['x'],args['y']])
                if name == 'preview':
                    return ['preview']
                if self.preview and self.preview['commands_sha256'] == digest(self.action):
                    self.decision = dict(command=self.action, reason=args['reason'],
                        preview_digest=digest(self.preview), previous_diagnostic_digest=self.previous)
                    self.preview = None
                    return [sense,*self.action,sense,'update','push']
            if name == 'reveal' and self.probes == 2:
                self.phase = 'develop'
                return ['frozen',dict(op='end_exploration'),sense,'acceptance']
        elif self.phase == 'develop':
            if name == 'plan':
                for key in ('start','end','origin'):
                    xy = args[key]
                    if len(xy) != 2 or any(type(x) not in (int,float) or not -.22 <= x <= .22 for x in xy):
                        raise ValueError('invalid plan coordinates')
                self.plan = commands(args['start'],args['end'])
                return ['acceptance']
            if name == 'deploy' and self.plan:
                self.attempts += 1
                self.phase = 'review' if self.attempts == 1 else 'done'
                binding = dict(world=digest(self.frozen),policy=digest(self.plan),
                               weights='none',feedback='closed_loop',tools=digest('station L1 v1'),
                               permissions=digest('two fixed L1 commands, then sense'))
                self.bindings.append(binding)
                sequence = [dict(op='deploy',**binding),*self.plan,sense,
                            dict(op='end_attempt',reason='stopped'),'acceptance']
                self.plan = None
                return sequence
        elif self.phase == 'review' and name == 'retry':
            self.phase = 'develop'
            return [sense,'acceptance']
        raise ValueError('unexpected tool or phase')

    def observe(self, event, data):
        if event == 'message' and not self.pending and self.phase != 'complete':
            return
        if not self.pending:
            if event == 'complete' and self.phase == 'done' and data == 'trial':
                self.phase = 'complete'
                return
            if event != 'tool':
                raise ValueError('unexpected operator event')
            self.pending = self.tool(data)
            return
        expected = self.pending.pop(0)
        if isinstance(expected, dict):
            if event != 'request' or digest(data) != digest(expected):
                raise ValueError('request differs from authorized action')
            self.op = data['op']
            self.pending.insert(0,'reply')
            return
        if expected != event:
            raise ValueError('out of order operator event')
        if event == 'preflight' and (data['passed'] is not True or data['mode'] != 'trial'):
            raise ValueError('failed preflight')
        if event == 'versions' and (not data['local'] or data['local'] != data['radar']):
            raise ValueError('revision mismatch')
        if event == 'instructions' and data != prompt(self.frozen.get('refinement')).split('Report limitations')[0] + INSTRUCTIONS:
            raise ValueError('unexpected operator instructions')
        if event == 'estimate':
            self.reconstructed = 'error' not in data
        if event == 'preview':
            if data['commands_sha256'] != digest(self.action):
                raise ValueError('preview action mismatch')
            self.preview = data
        if event == 'update':
            diag = data['result']['diagnostics']
            if diag['decision'] != self.decision:
                raise ValueError('unbound exploration decision')
            self.previous = digest(diag)
            self.probes += 1
        if event == 'acceptance' and data['tool'] != self.name:
            raise ValueError('wrong tool result')
        if event == 'reply':
            if self.op == 'sense':
                check_samples(data, False)
            elif self.op == 'trajectory':
                if set(data) != {'ok','elapsed_target_s','samples'} or data['ok'] is not True:
                    raise ValueError('incomplete trajectory or extra feedback')
                check_samples(data['samples'], True)
            elif self.op == 'end_exploration':
                if set(data) != {'phase','task'} or data['phase'] != 'development':
                    raise ValueError('invalid reveal')
                self.task = data['task']
            elif data != (dict(phase='deployment',attempt=self.attempts)
                          if self.op == 'deploy' else dict(phase='rework')):
                raise ValueError('invalid deployment acknowledgement')


def audit(trace, source):
    state = dict(updates=[],tools=[])
    public = journal(trace,state)
    target_hash = hashlib.sha256()
    frozen = json.loads(trace.with_suffix('.frozen').read_text())
    verify(frozen)
    protocol = state['protocol'] = Protocol(frozen)
    if frozen['models'] != frozen['history'][-1]['result']['models']:
        raise ValueError('final estimate mismatch')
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
        minimum = None
        elapsed = 0
        lifecycle = ['session']
        for line in source:
            target_hash.update(line.encode())
            row=json.loads(line, object_pairs_hook=unique_fields)
            if 'lifecycle' in row:
                event = row['lifecycle']['event']
                if event == 'reset':
                    elapsed = 0
                if (set(row) != {'lifecycle'} or not lifecycle or event != lifecycle.pop(0)):
                    raise ValueError('unexpected lifecycle event')
            else:
                if lifecycle:
                    raise ValueError('missing lifecycle event')
                if row['seq'] != count//2:
                    raise ValueError('invalid target sequence')
                if row['event'] == 'execution':
                    if count%2 == 0 or minimum is None:
                        raise ValueError('unexpected execution')
                    elapsed += 1
                else:
                    request = count%2 == 0
                    data = json.loads(row['data'], object_pairs_hook=unique_fields) if request else row['data']
                    if (row['event'] != ('request' if request else 'response') or
                            next(public,None)!=('request' if request else 'reply',data)):
                        raise ValueError('method/target transcript mismatch')
                    count += 1
                    if request:
                        lifecycle = {'end_exploration':['end_exploration','reset'],
                                     'deploy':['deploy'], 'end_attempt':['end_attempt']}.get(data['op'],[])
                        if data['op'] == 'sense' and protocol.name == 'retry':
                            lifecycle = ['reset']
                    elif protocol.op == 'end_attempt' and protocol.attempts == 2:
                        lifecycle = ['session_end']
                    if request and data['op'] == 'trajectory':
                        minimum = elapsed + sum(p['steps'] for p in data['waypoints'])
                    elif not request and minimum is not None:
                        # M24 advances at 1 ms, then checks rest every 100 ms.
                        if (elapsed < minimum or (elapsed-minimum)%100 or
                                round(data['elapsed_target_s']*1000) != elapsed):
                            raise ValueError('inconsistent trajectory ticks')
                        minimum = None
                    if request and data['op'] == 'deploy':
                        for key in ('world','policy','permissions','tools'):
                            artifact(data[key])
            yield row
        if next(public,None) is not None or count%2 or lifecycle:
            raise ValueError('unpaired request')

    report = evaluate(rows(),2)
    if (protocol.phase != 'complete' or report['session']['protocol'] != 'main'
            or report['session']['task'] != protocol.task
            or [a['binding'] for a in report['attempts']] != protocol.bindings
            or [r['next_attempt'] for r in report['resets']] != [1,2]
            or any(a['reason'] != 'stopped' for a in [report['exploration'],*report['attempts']])):
        raise ValueError('target lifecycle mismatch')
    if (not state['preflight']['passed'] or state.get('complete')!='trial' or 'failure' in state
            or state['frozen']!=frozen['sha256'] or state['versions']!=frozen['versions']
            or state['updates']!=frozen['history'] or not report['session_end']
            or len(report['attempts'])!=2 or len(state['tools'])>24):
        raise ValueError('incomplete run')
    return dict(report, target_sha256=target_hash.hexdigest(), trace=state['digest'],
                versions=state['versions'], tools=state['tools'], frozen=state['frozen'])


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]),sys.stdin),allow_nan=False))
