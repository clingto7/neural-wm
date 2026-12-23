"""One isolated thread, two blind probes, then precommitted Cartesian policies."""
import hashlib
import json
from time import monotonic

from m25_operator import images
from m36 import compute

INSTRUCTIONS = """
After your second probe and view, YOU MUST continue and call reveal. This
freezes the estimated models, ends exploration, and reveals your actual task.
Use only the public camera images and calibration to locate the object and
target yourself. Choose a policy using plan then deploy. Inspect the returned
images, call retry for a fresh initial observation, then plan and deploy again.
Only these two deployments. Do not call view after reveal. Keep short experiment
notes in reason. No evaluator is available. You have 24 total calls.
"""


def tools():
    xy = dict(type="array",items=dict(type="number"),minItems=2,maxItems=2)
    plan = dict(start=xy,end=xy,origin=xy,reason=dict(type="string",maxLength=500))
    return [dict(type="function",name=name,description=name,
                 inputSchema=dict(type="object",properties=props,required=list(props),
                                  additionalProperties=False))
            for name,props in [('reveal',{}),('plan',plan),('deploy',{}),('retry',{})]]


def commands(start, end):
    def path(*points):
        return dict(op="trajectory",level="L1",waypoints=[
            dict(steps=n,target=[*p,z]) for n,p,z in points])
    return [path((1800,start,.19),(1350,start,.029)),
            path((2300,end,.029),(1400,end,.19),(2100,[0.,-.16],.19))]


class Run:
    def __init__(self,trial,root):
        self.trial, self.root, self.s = trial, root, trial.session
        self.phase, self.n, self.plan = "blind", 0, None

    def pin(self, value):
        raw = json.dumps(value,sort_keys=True,allow_nan=False).encode()
        key = hashlib.sha256(raw).hexdigest()
        path = self.root/key
        if not path.exists():
            path.write_bytes(raw)
        return key

    def handle(self,name,args):
        items = []
        start = monotonic()
        if (name,self.phase) in (("reveal","blind"),("retry","review")) and self.n<2:
            if name=="reveal":
                frozen = self.trial.freeze()
                self.world = self.pin(frozen)
                self.s.record("frozen",frozen["sha256"])
                self.task = self.s.call(dict(op="end_exploration"))["task"]
            frame = self.s.call(dict(op="sense"))
            items = images(frame)
            self.phase = "develop"
            result = dict(task=self.task,goal="Align the entire object with the visible table marking.",
                camera={k:frame["top"][k] for k in ("K","world_T_camera")},
                instructions="Use plan with XY pairs in workstation metres between -0.22 and 0.22. "
                "origin is your estimated current position of the reconstructed geometry origin "
                "(use the initial orientation as an approximation). start and end are the chosen "
                "pusher centres. A vertical approach, single straight sweep at z=.029 and retraction "
                "will be performed. Compare previews if useful. Forecast is approximate, not a score. "
                "deploy freezes and runs only the last plan. Tool radius approximately .012 m.")
        elif name=="plan" and self.phase=="develop":
            if not args["reason"].strip() or not all(
                isinstance(p,list) and len(p)==2 and all(type(v) in (int,float) and -.22<=v<=.22 for v in p)
                for p in (args["start"],args["end"],args["origin"])):
                raise ValueError("invalid plan")
            action = commands(args["start"],args["end"])
            if self.trial.models:
                result = compute(dict(op="forecast",models=self.trial.models,origin=args["origin"],
                                      commands=action,versions=self.trial.versions,refinement=self.trial.refinement))
            else:
                result = {}
            self.plan = self.pin(action)
        elif name=="deploy" and self.phase=="develop" and self.plan:
            raw = (self.root/self.plan).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=self.plan:
                raise ValueError("policy changed")
            binding = dict(policy=self.plan, world=self.world, weights="none",
                           permissions=self.pin("two fixed L1 commands, then sense"),
                           tools=self.pin("station L1 v1"),feedback="closed_loop")
            self.s.call(dict(op="deploy",**binding))
            self.n += 1
            self.plan = None
            for action in json.loads(raw):
                reply = self.s.call(action)
                if "phase" in reply:
                    self.phase = "review" if reply["phase"]=="rework" else "terminated"
                    result = dict(status="interrupted")
                    break
            else:
                items = images(self.s.call(dict(op="sense")))
                self.s.call(dict(op="end_attempt",reason="stopped"))
                self.phase = "review"
                result = dict(status="executed", remaining=2-self.n)
        else:
            raise ValueError("out of order or no frozen plan")
        self.s.record("acceptance",dict(tool=name,result=result,wall_s=monotonic()-start))
        return [dict(type="inputText",text=json.dumps(result,allow_nan=False)),*items]
