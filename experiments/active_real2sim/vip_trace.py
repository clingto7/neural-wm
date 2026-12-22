"""Offline cross-check of the private simulator outputs and local operator log."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from vip_host import encode, MODEL
from vip_protocol import BUDGET, public, valid
from vip_live_audit import audit
from vip_loop import center, BLOCK


def events(path):
    previous = "0"*64
    for line in path.read_text().splitlines():
        item = json.loads(line)
        digest = item.pop("digest")
        if item["prev"]!=previous or hashlib.sha256(encode(item).encode()).hexdigest()!=digest:
            raise ValueError("broken log chain")
        previous = digest
        yield item["event"],item["data"],digest


def verify(path,root):
    if not __debug__:
        raise RuntimeError("run without -O")
    audit(root)
    row = json.loads((root/"score.json").read_text())
    assert row["mode"]=="operator"
    log = iter(events(path))
    name,meta,_ = next(log)
    cfg = meta["config"]
    assert name=="start" and meta["confirmed"] and cfg["model"]==MODEL
    assert cfg["isolatedDynamicTools"] and cfg["ephemeral"] and cfg["environments"]==[]
    assert cfg["sandbox"]=="read-only" and cfg["approvalPolicy"]=="never"
    from vip_host import specs
    assert cfg["dynamicTools"]==specs()
    seq = k = 0
    pending = None
    done = complete = False
    winner = None
    recommendation = None
    for event,data,digest in log:
        assert not complete
        if event=="message":
            continue
        if event=="complete":
            assert done and pending is None and data==dict(calls=seq,pushes=k)
            complete = True
            continue
        assert not done
        if event=="request":
            assert pending is None and data["reason"].strip()
            i,op,v = data["command"]
            assert i==seq<BUDGET and valid(op,v) and (seq==0)==(op=="build")
            pending = op
            print(i,op,v,data["reason"])
            continue
        assert event=="result" and pending and public(data)
        if "ranking" in data:
            assert op=="identify"
            winner = data["ranking"][0][0]
        if "options" in data:
            assert op=="simulate"
        if "scan" in data:
            assert op=="build" and row["track"]==bool(v)
        if "policy" in data:
            assert op=="train"
            with np.load(root/f"train-{seq}"/"policy.npz") as policy:
                assert data["policy"][:2]==[v,len(policy["ids"])]
                from vip_live import train
                np.testing.assert_allclose(train(policy["samples"]),policy["weights"],atol=1e-8)
                if v==3:
                    V = np.load(root/f"train-{seq}"/"values.npy")
                    assert V.shape[0]==2 and np.isfinite(V).all()
                recommendation = data["policy"][2]
        if "executed" in data:
            s = row["steps"][k]
            assert op in ("push","deploy") and data["executed"]==[s["id"]]
            assert op!="push" or v==s["id"]
            if op=="deploy" and recommendation is not None:
                assert recommendation==s["id"]
            recommendation = None
            assert s["winner"]==winner
            k += 1
        else:
            assert op not in ("push","deploy") or "error" in data
        assert data["step"]==k and data["done"]==(op=="stop" or k==4)
        np.testing.assert_allclose(data["goal"],center(row["goal"],BLOCK),atol=.0051)
        if k:
            np.testing.assert_allclose(data["observed"],center(row["steps"][k-1]["observed"],BLOCK),atol=.0051)
        done = data["done"]
        pending = None
        seq += 1
    assert complete and k==len(row["steps"])
    print("verified",seq,k,digest)


if __name__=="__main__":
    verify(*map(Path,sys.argv[1:]))
