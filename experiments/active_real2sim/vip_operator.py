"""Trusted simulator side. The operator never receives a Python environment."""
import json
from pathlib import Path
import sys
import numpy as np
from vip_live import (run, learn, deploy, relative, center, planar,
                      BLOCK, rollout, path_for, fit, HYP)
from vip_suite import values, rank
from vip_protocol import valid, public, BUDGET


def receive(seq):
    msg = json.loads(input())
    if (type(msg) is not list or len(msg)!=3 or type(msg[0]) is not int
            or msg[0]!=seq or seq>=BUDGET or not valid(*msg[1:])):
        raise ValueError("invalid command")
    return msg[1:]


def residuals(observed,pred,order):
    diff = observed-pred
    diff[:,2] = (diff[:,2]+180)%360-180
    return [[int(j),*diff[j].round(2).tolist()] for j in order]


class Operator:
    mode = "operator"
    index = 1

    def __init__(self):
        op,method = receive(0)
        if op!="build":
            raise ValueError("first request must build")
        self.track = bool(method)
        self.seq = 0
        self.pending = []
        self.policy = None
        self.trained = 0
        self.last = None

    def reply(self,pose,goal,k,done=False,**fields):
        data = dict(step=k,observed=center(planar(pose),BLOCK).round(2).tolist(),
                    goal=center(goal,BLOCK).round(2).tolist(),done=done,**fields)
        if self.last is not None:
            data["executed"] = [self.last]
            self.last = None
        if not public(data):
            raise ValueError("nonpublic reply")
        print("VIP "+json.dumps(data,allow_nan=False),flush=True)
        self.seq += 1

    def forecast(self,sims,pose,ref,belief,k,i,out):
        # No target state or measured joints available here. Freeze before execution.
        pred = np.stack([center(planar(rollout(m,pose,ref)[-1]),BLOCK) for m in sims])
        order = np.argsort(belief)
        with (out/f"forecast-{k}.npz").open("xb") as f:
            np.savez(f,pred=pred,order=order,action=i,pose=pose,belief=belief,ref=ref)
        self.previous = pred,order

    def choose(self,sims,ready,pose,goal,bank,belief,k,out):
        extra = {}
        if k==0:
            reg = json.loads((out/"registration.json").read_text())
            extra["scan"] = [reg["footprint_iou"],reg["proxy_iou"]]
        while True:
            self.reply(pose,goal,k,**extra)
            op,v = receive(self.seq)
            extra = dict(error=[1])
            if op=="stop":
                return None
            if op=="check" and k:
                extra = dict(residuals=residuals(center(planar(pose),BLOCK),*self.previous))
            if op=="identify" and self.pending:
                for args in self.pending:
                    belief += fit(sims,*args)
                self.pending.clear()
                extra = dict(ranking=[[int(j),round(float(belief[j]),7),
                                       *np.round(np.array(HYP[j][1])*1000,1).tolist()]
                                      for j in np.argsort(belief)])
            if op=="simulate":
                # 0: all hypotheses with short probes. 1/2: task actions.
                order = np.argsort(belief)
                models = order if not v else order[:1 if v==1 else 3]
                ids = range(48) if v else range(1,48,4)
                options = []
                for i in ids:
                    try:
                        ref = path_for(sims[0],ready,pose,bank[i])
                    except ValueError:
                        continue
                    a = np.stack([center(planar(rollout(sims[j],pose,ref)[-1]),BLOCK)
                                  for j in models])
                    yaw = np.degrees(np.angle(np.exp(1j*np.radians(a[:,2])).mean()))
                    a[:,2] = yaw+(a[:,2]-yaw+180)%360-180
                    options.append([i,*a.mean(0).round(2).tolist(),*a.std(0).round(2).tolist()])
                extra = dict(options=options)
            if op=="train":
                folder = out/f"train-{self.seq}"
                folder.mkdir()
                self.policy = learn(sims[belief.argmin()],ready,pose,bank,folder)
                self.trained = v
                if v==3:
                    with np.load(folder/"policy.npz") as p:
                        self.deltas = p["samples"][:,0]
                    self.V = values(self.deltas)
                    np.save(folder/"values.npy",self.V)
                choice = self.predict(sims[0],ready,pose,goal,bank,k)
                extra = dict(policy=[v,len(self.policy[0]),choice[0] if choice else -1])
            if op=="deploy" and self.policy:
                choice = self.predict(sims[0],ready,pose,goal,bank,k)
                if choice:
                    self.last = choice[0]
                    return choice
                extra = dict(error=[2])
            if op=="push":
                try:
                    ref = path_for(sims[0],ready,pose,bank[v])
                except ValueError:
                    extra = dict(error=[3])
                    continue
                self.last = v
                return v,ref

    def predict(self,m,ready,pose,goal,bank,k):
        if self.trained==1:
            return deploy(m,ready,pose,goal,bank,self.policy)
        for j in rank(relative(planar(pose),goal),self.deltas,self.V,min(3,4-k)):
            i = self.policy[0][j]
            try:
                return i,path_for(m,ready,pose,bank[i])
            except ValueError:
                continue
        return None


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    for name in ("path","asset","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--scene",type=int,choices=range(3),default=1)
    args = parser.parse_args()
    operator = Operator()
    operator.index = args.scene
    run(args.path,args.asset,args.out,None,True,operator)
