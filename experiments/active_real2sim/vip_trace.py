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
    tools = specs()
    current = cfg["dynamicTools"]==tools
    assert current or cfg["dynamicTools"]==[t for t in tools if t["name"]!="check"]
    last_obs = None
    last_errors = None
    losses = np.zeros(10)
    if current:
        assert len(list(root.glob("forecast-*.npz")))==len(row["steps"])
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
            assert current or op!="check"
            pending = op
            print(i,op,v,data["reason"])
            continue
        assert event=="result" and pending and public(data)
        if "ranking" in data:
            assert op=="identify"
            winner = data["ranking"][0][0]
            ranking = data["ranking"]
            assert sorted(x[0] for x in ranking)==list(range(10))
            for j,loss,_,_ in ranking:
                losses[j] = loss
        if "residuals" in data:
            assert current and op=="check" and k and data["residuals"]==last_errors
        if op=="check" and k:
            assert "residuals" in data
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
            if current:
                from vip_operator import residuals
                from vip_loop import planar
                with np.load(root/f"forecast-{k}.npz") as f, np.load(root/f"push-{k}.npz") as push:
                    assert int(f["action"])==s["id"] and f["pred"].shape==(10,3)
                    assert np.isfinite(f["pred"]).all()
                    np.testing.assert_array_equal(f["ref"],push["reference"])
                    np.testing.assert_array_equal(f["order"],np.argsort(f["belief"]))
                    np.testing.assert_allclose(f["belief"],losses,atol=5.1e-8,rtol=0)
                    np.testing.assert_allclose(center(planar(f["pose"]),BLOCK),last_obs,atol=.0051)
                    last_errors = residuals(center(s["observed"],BLOCK),f["pred"],f["order"])
            k += 1
        else:
            assert op not in ("push","deploy") or "error" in data
        assert data["step"]==k and data["done"]==(op=="stop" or k==4)
        np.testing.assert_allclose(data["goal"],center(row["goal"],BLOCK),atol=.0051)
        if k:
            np.testing.assert_allclose(data["observed"],center(row["steps"][k-1]["observed"],BLOCK),atol=.0051)
        last_obs = data["observed"]
        done = data["done"]
        pending = None
        seq += 1
    assert complete and k==len(row["steps"])
    print("verified",seq,k,digest)


if __name__=="__main__":
    verify(*map(Path,sys.argv[1:]))
