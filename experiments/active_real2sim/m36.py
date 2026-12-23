"""Blind trial. The operator can send numbers and labels, never paths or code."""
import json
import subprocess
import time

import numpy as np

from m32 import initialize, snapshot
from m34 import digest, motions, SCALES
from m25_sandbox import SSH

TASK = """Study an unknown object on a simulated Panda tabletop. First view the raw
images, then reconstruct once from the current RGB-D pair. Initialize 2 or 3
distinct physical hypotheses, most plausible first. Choose mass in kg (shared),
and choose which of table_friction, tool_friction, com_x, com_y to fit. Supply
the SAME subset in each hypothesis and bounds [low,high] for each. COM offsets
are metres relative to reconstructed origin. Give short public experiment notes
in reason. Then preview a push, and push with exactly those x,y. Inspect the
images and updated diagnostics before deciding the second preview and push.
You may compare previews. No reset. First sweep goes from (x,-.16) to (x,y-.02)
then second from (-.16,y) to (x,y), tool height .029 metres. Choose x,y within
[-.09,.09] workstation metres. Two pushes total, 14.6 simulated seconds.
Report limitations after both. No delegation. At most 20 tool calls."""


def prompt(refinement):
    if not refinement:
        return TASK
    return TASK.replace("com_x, com_y", "com_x, com_y, mass, Izz, tool_restitution").replace(
        "the SAME subset", "the SAME subset (mass in kg overrides shared mass, Izz in kg m^2 must be physically valid, restitution in [0,1])").replace(
        "You may compare previews.", "Compare at least two previews before each probe and explain your selection.")


def parameters(refinement):
    return [*SCALES, "mass","Izz","tool_restitution"] if refinement else list(SCALES)


def tools(single=False, refinement=None):
    number = dict(type="number")
    def obj(props):
        return dict(type="object", properties=props, additionalProperties=False)
    params = obj({k:number for k in parameters(refinement)})
    bounds = obj({k:dict(type="array",items=number,minItems=2,maxItems=2) for k in parameters(refinement)})
    note = dict(type="string",maxLength=500)
    move = dict(x=number,y=number,reason=note)
    init = dict(mass=number,hypotheses=dict(type="array",items=params,minItems=1 if single else 2,maxItems=1 if single else 3),
                bounds=bounds,reason=note)
    return [dict(type="function", name=k, description=k,
                 inputSchema=dict(obj(p),required=list(p)))
            for k,p in [('initialize',init),('preview',move),('push',move)]]


def provenance(station):
    local = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    remote = subprocess.check_output(SSH+[
        'cd ~/ws/neural-wm-runs/active-real2sim/code && '
        'test -z "$(git --no-optional-locks status --porcelain)" && git rev-parse HEAD'
    ],text=True,timeout=20).strip()
    if local != remote or subprocess.check_output(["git","status","--porcelain"],text=True):
        raise RuntimeError("trial requires matching clean local and radar revisions")
    return dict(local=local, radar=remote, station_sha256=digest(station))


def compute(job):
    command = ('cd ~/ws/neural-wm-runs/active-real2sim/code/experiments/active_real2sim && '
               'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 && '
               'taskset -c 1 ~/ws/.venvs/mesh/bin/python -B m36_worker.py')
    result = subprocess.run(SSH+[command], text=True, capture_output=True, timeout=160,
                            input=json.dumps(job, allow_nan=False))
    if result.returncode:
        raise RuntimeError(result.stderr[-1200:])
    return json.loads(result.stdout)


class Trial:
    def __init__(self, session, worker=compute, *, versions=None, single=False, refinement=None):
        self.refinement = refinement
        self.versions, self.single = versions, single
        self.session, self.worker = session, worker
        self.world = self.models = self.preview = self.previous = None
        self.history = []
        self.last_lines = None

    def invoke(self, name, args):
        if self.world is None or len(self.history) >= 2 or not args['reason'].strip():
            raise ValueError('wrong phase or missing note')
        if name == 'initialize':
            options, bounds = args['hypotheses'], args['bounds']
            if (self.models or len(options) not in ((1,) if self.single else (2,3)) or not bounds or
                    set(bounds)-set(parameters(self.refinement)) or any(set(o)!=set(bounds) for o in options)
                    or len(set(map(digest,options))) != len(options)):
                raise ValueError('invalid hypotheses')
            self.initial = self.models = [snapshot(self.world, initialize(
                self.world, mass=o.get('mass',args['mass']), opened=list(bounds), values=o, bounds=bounds))
                for o in options]
            pose = np.eye(3)
            pose[:2,2] = self.world['origin_m'][:2]
            self.poses = [pose.tolist() for _ in options]
            return dict(opened=list(bounds), count=len(options))
        xy = [args['x'], args['y']]
        if not self.models or not all(type(v) in (float,int) and -.09 <= v <= .09 for v in xy):
            raise ValueError('initialize first and stay in bounds')
        commands = motions(bool(self.history), xy)
        job = dict(models=self.models, poses=self.poses, versions=self.versions, refinement=self.refinement)
        if name == 'preview':
            result = self.worker(dict(job,op='compare',commands=commands))
            self.preview = (xy, digest(result))
            return result
        if name != 'push' or not self.preview or self.preview[0] != xy:
            raise ValueError('preview this exact action first')
        decision = dict(command=commands, reason=args['reason'], preview_digest=self.preview[1],
                        previous_diagnostic_digest=self.previous)
        self.preview = None
        start = time.monotonic()
        sense = dict(op='sense')
        lines = [json.dumps(self.session.call(c), allow_nan=False)+'\n'
                 for c in [sense,*commands,sense]]
        if self.refinement and self.refinement.get("joint"):
            job["previous"] = self.last_lines
            self.last_lines = lines
        result = self.worker(dict(job,op='advance',lines=lines,decision=decision))
        self.models, self.poses = result['models'], result['poses']
        diag = result['diagnostics']
        self.previous = digest(diag)
        self.history.append(dict(result=result,wall_s=time.monotonic()-start))
        self.session.record('update',self.history[-1])
        return dict(diagnostics=diag, predicted_poses=self.poses)

    def freeze(self):
        if len(self.history)!=2:
            raise ValueError('incomplete exploration')
        data = dict(version='m36-1', versions=self.versions, initial=self.initial, models=self.models, history=self.history)
        if self.refinement:
            data["refinement"] = self.refinement
        return dict(data, sha256=digest(data))


def verify(data):
    body = dict(data)
    if body.pop('sha256') != digest(body) or body['version']!='m36-1' or len(body['history'])!=2:
        raise ValueError('invalid trial binding')
