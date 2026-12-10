"""Small matched-budget MOVi-A phase-sampling pilot; evaluates validation only."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.dynamics.evaluate import write_csv
from experiments.dynamics.model import LocalImpulseGNN, load_response
from experiments.dynamics.physics import graph
from experiments.dynamics.scene import load_scene, mesh
from experiments.dynamics.train import batch_loss, sample
from experiments.scale.evaluate import impulse
from experiments.scale.fit import selected_frames
from experiments.transfer.evaluate import geometry_gate, rollout


def main(root, output):
    torch.set_num_threads(1)
    records = json.loads((root / "manifest.json").read_text())["scenes"]
    train = [r for r in records if r["split"] == "train" and r["row"] < 32]
    val = [r for r in records if r["split"] == "validation" and 12 <= r["row"] < 36]

    def read(record):
        path = root / record["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"source mismatch {path}")
        return load_scene(path, 128)

    scenes = [read(r) for r in train]
    original = []
    bins = defaultdict(list)
    for i, (s, r) in enumerate(zip(scenes, train)):
        base = set(selected_frames(s, r))
        flags = defaultdict(dict)
        for event in r["events"]:
            t, pair = event["frame"], tuple(event["pair"])
            for name, shift in (("impact",0),("pre",-1),("post",1)):
                flags[t+shift].setdefault(name,set()).add(pair)
        support = {f for w in r["windows"] for f in range(w["start"],w["end"])}
        for t in sorted((set(flags) | base | support) & set(range(479))):
            state = s.state(t)
            g = graph(s.bodies,state,s.margin,s.gravity)
            if not len(g.i):
                continue
            key = (i,t)
            if t in base:
                original.append(key)
            pairs = set(zip(g.owner[g.i].tolist(),g.owner[g.j].tolist()))
            dv = (s.arrays["velocities"][t+1]-s.arrays["velocities"][t]-s.gravity*s.dt)
            strengths = np.linalg.norm(dv, axis=1)*s.arrays["mass"]
            label = "support" if t in support else "other"
            for phase in ("impact","pre","post"):
                targets = flags[t].get(phase,set()) & pairs
                if phase != "impact":
                    targets = {p for p in targets if max(strengths[list(p)]) <= .3}
                if targets:
                    label = phase
                    break
            bins[label].append(key)
    output.mkdir(parents=True,exist_ok=True)
    (output/"sampling-pools.json").write_text(json.dumps(
        dict(train=[r["scene"] for r in train],validation=[r["scene"] for r in val],
             original=len(original), stratified={k:len(v) for k,v in bins.items()}),indent=2))
    names=["impact","pre","post","support","other"]
    if any(not bins[k] for k in names):
        raise ValueError("empty phase bin")
    @lru_cache(maxsize=64)
    def get(i,t):
        return sample(scenes[i],t)
    rows=[]
    for seed in (1901,1902,1903):
        for mode in ("original","stratified"):
            torch.manual_seed(seed)
            rng=np.random.default_rng(seed)
            model=LocalImpulseGNN(48)
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            for update in range(240):
                pools = [original]*5 if mode=="original" else [bins[k] for k in names]
                batch=[get(*pool[rng.integers(len(pool))]) for pool in pools]
                opt.zero_grad()
                loss=batch_loss(model,batch,.04)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
                opt.step()
            path=output/f"{mode}-{seed}.pt"
            torch.save(dict(state_dict=model.state_dict(),width=48,dt=1/240),path)
            net=load_response(path)
            for r in val:
                event=next((e for e in r["events"] if 8<=e["frame"]<=439),None)
                if event is None:continue
                t,ids=event["frame"],event["pair"]
                s=read(r)
                for gate,fn in (("off",net),("on",geometry_gate(s,mesh,net))):
                    prev=impulse(s,t-1,ids,fn)
                    obs=impulse(s,t,ids,fn)
                    rows.append(dict(scene=r["scene"],seed=seed,mode=mode,gate=gate,frame=t,
                                     ids=",".join(map(str,ids)),quiet=prev["gt_j_Ns"]<=.3,
                                     early=prev["gt_j_Ns"]<=.3 and prev["pred_pair_j_Ns"]>.3,
                                     vector_error=obs["pair_vector_Ns"],
                                     **rollout(s,t,ids,fn)))
            write_csv(output/"sampling.csv",rows)
            print(seed,mode,len(rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.data,args.output)
