"""Agent-authored rewards on relabelled estimated-world stroke transitions."""
import base64
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from m4_package import digest
from m4_reward_policy import choose
from m4_sandbox import execute
from m4_workspace import Workspace

DRIVER = '''
import base64,json,struct,sys
data=json.load(sys.stdin)
ys=[float(reward(g,f,a)) for f,a in data["rows"] for g in data["goals"]]
print(base64.b64encode(struct.pack("<%df"%len(ys),*ys)).decode())
'''


class RewardWorkspace(Workspace):
    instructions = """No delegation. Use reveal to read the public task example and estimated footprint.
Design your own Python reward for this task, run train and use feedback to revise
at least once. Call publish with the selected revision and a brief empirical reason.
Maximum 6 training calls. No private scores. Report limitations.
train takes code defining reward(goal, final, action) returning a finite scalar to
maximize, standard library only, no prints. goal and final are [x,y,yaw] relative
to an upright start, metres/radians. action is [normalized lateral contact, lateral
travel, forward travel], each in [-1,1]. One forward stroke per deployment.
Training fits one least-squares Q head per stroke on [1,x/.05,y/.05,yaw/.35,
squared norm of normalized goal] using estimated-world outcomes relabelled with 32
goals. Feedback is an approximate replay on other estimated-world outcomes of the
same actions, translated to different starts, with 32 other goals. Development
diagnostics only. Deployment uses fixed top RGB registration and the learned heads.
Provide a short change rationale as reason with train and publish."""

    def tools(self):
        result = []
        for name,fields in (("reveal",()),("train",("code","reason")),("publish",("version","reason"))):
            props = {k:dict(type="integer") if k=="version" else dict(type="string",maxLength=12000)
                     for k in fields}
            result.append(dict(type="function", name=name, description=name,
                               inputSchema=dict(type="object",properties=props,required=list(fields),
                                                additionalProperties=False)))
        return result

    def prepare(self, root):
        data = root/"teacher"/"train.jsonl"
        world = root/"world"
        meta = json.loads((root/"teacher"/"summary.json").read_text())
        snapshot = world/"snapshot.json"
        if (digest(world/"manifest.json") != meta["manifest_sha256"] or
                digest(snapshot) != json.loads((world/"manifest.json").read_text())["files"]["snapshot.json"]):
            raise ValueError("inconsistent training world")
        shutil.copyfile(snapshot,self.work/"world")
        rows = [json.loads(line) for line in data.read_text().splitlines()]
        n = meta["n"]
        if n < 64 or n > 80 or len(rows) != n*2 or any(
                not r["ok"] or r["start"][2] != 0 for r in rows):
            raise ValueError("expected paired successful upright strokes")
        if any(a["action"] != b["action"] for a,b in zip(rows,rows[n:])):
            raise ValueError("unpaired actions")
        self.actions = [r["action"] for r in rows[:n]]
        self.goals, self.dev_goals = np.split(np.array([np.subtract(r["goal"],r["start"])
                                                         for r in rows[:64]]),2)
        self.train_end, self.dev_end = np.split(np.array([np.subtract(r["final"],r["start"])
                                                          for r in rows]),2)
        self.record("replay",dict(data=digest(data),world=digest(snapshot),actions=n,
                                  generation_wall_s=meta["wall_s"],seed=meta["seed"]))
        self.versions = {}
        self.calls = 0

    def fit(self, code):
        packet = dict(rows=list(zip(self.train_end.tolist(),self.actions)),goals=self.goals.tolist())
        with tempfile.TemporaryDirectory() as work:
            result = execute(Path(work), code+"\n"+DRIVER, packet)
        if result["status"]:
            return dict(error=result["stderr"][-800:] or "reward failed")
        y = np.frombuffer(base64.b64decode(result["stdout"].strip(),validate=True),"<f4")
        if y.size != len(self.actions)*32 or not np.isfinite(y).all():
            raise ValueError("expected finite rewards")
        g = self.goals/[.05,.05,.35]
        X = np.column_stack((np.ones(len(g)),g,np.sum(g*g,axis=1)))
        weights = np.linalg.lstsq(X,y.reshape(-1,32).T,rcond=None)[0].T.tolist()
        ids = [choose(weights,v) for v in self.dev_goals]
        delta = self.dev_end[ids]-self.dev_goals
        mm = 1000*np.linalg.norm(delta[:,:2],axis=1)
        deg = np.abs(np.rad2deg(np.arctan2(np.sin(delta[:,2]),np.cos(delta[:,2]))))
        path = self.out/f"weights-{self.calls}.json"
        path.write_text(json.dumps(dict(actions=self.actions,weights=weights),allow_nan=False))
        self.versions[self.calls] = (code,path)
        return dict(version=self.calls,weights=digest(path),distinct_actions=len(set(ids)),
                    mean_xy_mm=float(mm.mean()),mean_angle_deg=float(deg.mean()),
                    within_15mm_10deg=int(((mm<=15)&(deg<=10)).sum()),
                    within_30mm_15deg=int(((mm<=30)&(deg<=15)).sum()),
                    mean_signed_error=delta.mean(0).tolist(),
                    worst_xy=dict(goal=self.dev_goals[mm.argmax()].tolist(),
                                  final=self.dev_end[ids[mm.argmax()]].tolist()))

    def invoke(self, tool, args):
        if self.finished or not any(t["name"] == tool and set(args)==set(t["inputSchema"]["required"])
                                    for t in self.tools()):
            raise ValueError("wrong tool")
        if tool=="reveal":
            task = super().invoke(tool,args)
            return dict(task,boxes_m=json.loads((self.work/"world").read_text())["world"]["boxes_m"])
        if self.task is None or not isinstance(args["reason"],str) or not args["reason"].strip():
            raise ValueError("missing brief or reason")
        if tool=="train":
            if self.calls >= 6:
                return dict(error="trial budget exhausted")
            self.calls += 1
            start = time.monotonic()
            self.record("reward",dict(version=self.calls,**args))
            try:
                feedback = self.fit(args["code"])
            except (TypeError,ValueError,subprocess.TimeoutExpired) as exc:
                feedback = dict(error=type(exc).__name__)
            self.record("feedback",dict(call=self.calls,wall_s=time.monotonic()-start,result=feedback))
            return feedback
        if len(set(code for code,_ in self.versions.values())) < 2:
            return dict(error="need at least two distinct successful revisions")
        if type(args["version"]) is not int:
            raise ValueError("invalid version")
        _,path = self.versions[args["version"]]
        self.record("selection",dict(weights=digest(path),**args))
        package = self.work/"package"
        for src,name in ((path,"weights"),(self.work/"world","world"),
                         (Path(__file__).with_name("m4_reward_policy.py"),"policy.py"),
                         (Path(__file__).with_name("m4_stroke.py"),"m4_stroke.py")):
            shutil.copyfile(src,package/name)
        (package/"policy.json").write_text(json.dumps(dict(entry="policy.py",dependencies={},
            permissions=["L1"],feedback="closed_loop",agent=None)))
        return self.export()
