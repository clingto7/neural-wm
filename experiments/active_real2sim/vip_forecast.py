"""Offline diagnostic only. All errors are against subsequent visual observations."""
from pathlib import Path
import json
import sys
import numpy as np
from vip_loop import BLOCK, center
from vip_trace import events, verify


def metrics(pred,observed):
    delta = pred[:,:2]-observed[:2]
    mean = delta.mean(0)
    err = np.linalg.norm(mean)
    spread = np.linalg.norm(delta.std(0))
    nearest = np.linalg.norm(delta,axis=1).min()
    # Projection on the mean error direction bounds distance to the convex hull.
    gap = max(0.,np.min(delta @ mean)/err) if err else 0.
    return np.array([err,spread,nearest,gap])


def compare(folder):
    stats = []
    replays = []
    for i in range(3):
        trace = folder/f"trace-{i}.jsonl"
        root = folder/f"m20-operator-{i}"
        verify(trace,root)
        row = json.loads((root/"score.json").read_text())
        assert row["index"]==i
        checks = [data["step"] for event,data,_ in events(trace)
                  if event=="result" and "residuals" in data]
        file = folder/f"replay-{i}.jsonl"
        measured = None
        if file.exists():
            measured = [json.loads(line) for line in file.read_text().splitlines()]
            assert len(measured)==len(row["steps"])
        for k,s in enumerate(row["steps"]):
            observed = center(s["observed"],BLOCK)
            with np.load(root/f"forecast-{k}.npz") as f:
                pred = f["pred"][f["order"]]
                sizes = (3,10)
                m = np.stack([metrics(pred[:n],observed) for n in sizes])
                print("forecast",i,k+1,s["id"],k+1 in checks,m.ravel().round(2))
                stats.append(m)
                if measured is not None:
                    r = measured[k]
                    assert r["step"]==k and r["action"]==s["id"]
                    actual_arm = np.asarray(r["pred"])[f["order"]]
                    assert actual_arm.shape==pred.shape and np.isfinite(actual_arm).all()
                    replays.append(np.stack([metrics(actual_arm[:n],observed) for n in sizes]))
                    print("measured",i,k+1,replays[-1].ravel().round(2))
    if stats:
        all_stats = np.stack(stats)
        print("count",len(stats),"median",np.median(all_stats,axis=0))
        print("over 7 mm",(all_stats>7).sum(0))
        if replays:
            assert len(replays)==len(stats)
            measured_stats = np.stack(replays)
            print("replay median",np.median(measured_stats,axis=0))
            print("replay over 7 mm",(measured_stats>7).sum(0))


if __name__=="__main__":
    compare(Path(sys.argv[1]))
