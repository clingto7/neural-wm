"""Refit the archived public probes in order. Never feed deployment results into fitting."""
import argparse
import json
from pathlib import Path
import torch

from acceptance import commands
from geometry_ab import compact
from m31_operator import Reconstruction
from m36 import Trial
from m36_worker import run


class Playback:
    def __init__(self, stream, out):
        self.rows = map(json.loads,stream)
        self.out = out

    def record(self,event,data):
        print(json.dumps(dict(event=event,data=data),allow_nan=False),file=self.out,flush=True)

    def call(self,request):
        row=next(self.rows)
        if row["event"]!="request" or row["data"]!=request:
            raise ValueError("unmatched recorded action")
        response=next(self.rows)
        if response["event"]!="reply":
            raise ValueError("missing public observation")
        self.record("reply",response["data"])
        return response["data"]


def replay(trace,out,steps,joint=False):
    out.mkdir()
    with trace.open() as stream,(out/'replay').open('x') as recording:
        session=Playback(stream,recording)
        fit=dict(steps=steps,joint=joint,solver="impulse",renderer="soft")
        trial=Trial(session,worker=run,refinement=fit)
        builder=Reconstruction(out)
        for row in session.rows:
            if row["event"]!="tool":
                continue
            name,args=row["data"]["tool"],row["data"]["arguments"]
            if name=="reveal":
                break
            if name in ("view","reconstruct"):
                frame=session.call(dict(op="sense"))
                if name=="reconstruct":
                    builder(frame)
                    trial.world=compact(builder.world)
            else:
                trial.invoke(name,args)
        frozen=trial.freeze()
        (out/'model').write_text(json.dumps(frozen,allow_nan=False))
        # Fixed recorded policy plans only. No new action selection or task scores.
        forecasts=[]
        for row in session.rows:
            if row['event']=='tool' and row['data']['tool']=='plan':
                args=row['data']['arguments']
                job=dict(op='forecast',origin=args['origin'],commands=commands(args['start'],args['end']))
                forecasts.append({k:run(dict(job,models=frozen[k],refinement=r))
                        for k,r in [('initial',fit),('models',fit)]})
        (out/'plans').write_text(json.dumps(forecasts,allow_nan=False))
        return frozen["sha256"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('trace',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--steps',type=int,default=5)
    p.add_argument('--joint',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    print(replay(args.trace,args.out,args.steps,args.joint))
