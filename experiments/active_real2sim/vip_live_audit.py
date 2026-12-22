"""Offline inspection only. Run after decisions have been frozen."""
import json
from pathlib import Path
import sys
import numpy as np
from vip_live import actions, relative, train
from vip_loop import center, BLOCK, error
from vip_audit import overlap


def audit(root):
    row = json.loads((root/"score.json").read_text())
    if "mode" in row:
        from vip_suite import scenario, rank
        for key,expected in zip(("weight","mu","initial","goal"),scenario(row["index"])):
            np.testing.assert_allclose(row[key],expected)
    with np.load(root/"views.npz") as scan, np.load(root/"bridge.npz") as bridge:
        np.testing.assert_array_equal(scan["ticks"],[400,1900,4500])
        np.testing.assert_array_equal(scan["joints"][-1],bridge["joints"][0])
        joint,tick = bridge["joints"][-1],int(bridge["end"])
        assert tick==4500+10*(len(bridge["joints"])-1)
    operator = row.get("mode")=="operator"
    previous,total = None,0
    assert len(row["steps"])<=4
    for k,s in enumerate(row["steps"]):
        with np.load(root/f"push-{k}.npz") as f:
            assert int(f["start"])==tick
            j,rgb = f["joints"],f["rgb"]
            assert j.shape==((s["tick"]-tick)//10+1,14)
            assert rgb.shape==((s["tick"]-tick)//100+1,256,256,3)
            np.testing.assert_array_equal(joint,j[0,:len(joint)])
            if previous is not None:
                np.testing.assert_array_equal(previous,rgb[0])
            previous,joint,tick = rgb[-1],j[-1],s["tick"]
        bank = actions([.035,.055,.085,.115] if k or operator else [.055])
        np.testing.assert_allclose(bank[s["id"]],s["action"])
        if operator:
            assert s["loss"] is None
            continue  # Identification is explicitly requested and checked in vip_trace.
        if row["interactive"] or not k:
            packet = json.loads((root/f"request-{k}.json").read_text())
            assert s["id"] in [v[0] for v in packet["options"]]
        else:
            with np.load(root/"policy.npz") as p:
                np.testing.assert_allclose(p["weights"],train(p["samples"]))
                x = relative(row["steps"][k-1]["observed"],row["goal"])
                j = list(p["ids"]).index(s["id"])
                if row.get("mode")=="dp":
                    V = np.load(root/"values.npy")
                    assert j in rank(x,p["samples"][:,0],V,4-k)
                else:
                    gains = np.r_[x,1.] @ p["weights"]
                    assert gains[j]>0
        total = total+np.array(s["loss"])
        assert s["winner"]==total.argmin()
    err = error(center(row["actual"],BLOCK),center(row["goal"],BLOCK))
    np.testing.assert_allclose(err,row["error"])
    assert row["success"]==bool((err<=[7,7]).all() and row["lift_mm"]<10 and row["home_rad"]<.01)
    if row["steps"]:
        # Diagnostic only, known 40 mm top plane and unobscured orange silhouette.
        with np.load(root/f"push-{k}.npz") as f:
            im = previous.astype(float)
            y,x = np.where(im[:,:,0]-im[:,:,2]>65)
            cam = f["camera"]
            ray = cam[:3,:3] @ np.linalg.solve(f["K"],[x.mean()+.5,y.mean()+.5,1.])
            xy = 1000*(cam[:3,3]+ray*(BLOCK.height-cam[2,3])/ray[2])[:2]
        goal = center(row["goal"],BLOCK)
        visual = error(center(s["observed"],BLOCK),goal)
        print("visual mm/deg",visual,"mask mm",np.linalg.norm(xy-goal[:2]))
    print(root.name,tick,err,overlap(row["actual"],row["goal"]),row["success"])


if __name__=="__main__":
    for folder in sys.argv[1:]:
        audit(Path(folder))
