"""Offline paired checks for local copies of M1.8 runs. Never import from a controller."""
import json
from pathlib import Path
import sys
import numpy as np
from vip_live_audit import audit
from vip_loop import center, BLOCK, error


def verify_mailbox(folder,root,row):
    for k,s in enumerate(row["steps"]):
        packet = json.loads((folder/f"obs-{k}.json").read_text())
        assert packet==json.loads((root/f"request-{k}.json").read_text())
        assert json.loads((folder/f"act-{k}.json").read_text())==s["id"]
        assert set(packet)=={"step","observed","goal","options","models"}
        assert packet["step"]==k and packet["models"]==(3 if k else 10)
        np.testing.assert_allclose(packet["goal"],center(row["goal"],BLOCK),atol=.051)
        if k:
            last = center(row["steps"][k-1]["observed"],BLOCK)
            np.testing.assert_allclose(packet["observed"],last,atol=.051)
    terminal = json.loads((folder/"done.json").read_text())
    if row.get("track"):
        assert set(terminal)=={"done","observed","goal"} and terminal["done"]
        if row["steps"]:
            last = center(row["steps"][-1]["observed"],BLOCK)
            np.testing.assert_allclose(terminal["observed"],last,atol=.051)


def compare(root,version,mailbox):
    pairs = {}
    for mode in ("linear","dp","agent"):
        stats = []
        for i in ([1] if mode=="agent" else range(3)):
            path = root/f"m18-{mode}-{i}-{version}"
            audit(path)
            row = json.loads((path/"score.json").read_text())
            assert (row["index"],row["mode"],row.get("track",False))==(i,mode,version=="v2")
            base = pairs.setdefault(i,path)
            for name in ("views","bridge","asset"):
                with np.load(base/f"{name}.npz") as a, np.load(path/f"{name}.npz") as b:
                    assert set(a.files)==set(b.files)
                    for key in a.files:
                        np.testing.assert_array_equal(a[key],b[key])
            if mode=="agent":
                verify_mailbox(mailbox,path,row)
            if row["steps"]:
                pred = center(row["steps"][-1]["observed"],BLOCK)
                tracking = error(pred,center(row["actual"],BLOCK))
                stats.append([*row["error"],row["success"],*tracking])
                print("ids",[s["id"] for s in row["steps"]])
        if stats:
            print("average",mode,len(stats),np.mean(stats,axis=0))


if __name__=="__main__":
    compare(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
