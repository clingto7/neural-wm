"""Offline-only checks. Never imported by the controller."""
import json
from pathlib import Path
import sys
import numpy as np
from vip_loop import BLOCK, center, error, scenes


def overlap(actual,goal):
    # 0.5 mm sample grid in the ground-truth T footprint, no workspace cropping.
    x,y = np.meshgrid(np.arange(-99.75,100,.5),np.arange(-99.75,100,.5))
    valid = (abs(x)<25)|(y>50)
    xy = x[valid]+1j*y[valid]
    relative = (xy*np.exp(1j*np.radians(actual[2]))+complex(*actual[:2])
                -complex(*goal[:2]))*np.exp(-1j*np.radians(goal[2]))
    a,b = relative.real,relative.imag
    iop = np.mean((abs(a)<=100)&(abs(b)<=100)&((abs(a)<=25)|(b>=50)))
    return iop/(2-iop),iop


def audit(folder):
    rows = list(map(json.loads,(folder/"scores.jsonl").read_text().splitlines()))
    assert [r["tag"] for r in rows]==[f"{i}-{v}" for i in range(3) for v in ("hid","vis")]
    stats = []
    for r in rows:
        meta = list(scenes())[int(r["tag"][0])]
        for value,key in zip(meta,("weight","mu","initial","goal")):
            np.testing.assert_allclose(value,r[key],atol=1e-10)
        tick,previous,total = 0,None,0
        for k,step in enumerate(r["steps"]):
            with np.load(folder/(r["tag"]+f"-{k}.npz")) as f:
                assert int(f["start"])==tick
                j,rgb = f["joints"],f["rgb"]
                assert j.shape==((step["tick"]-tick)//10+1,14)
                assert rgb.shape==((step["tick"]-tick)//100+1,256,256,3)
                if previous is not None:
                    np.testing.assert_array_equal(j[0],previous[0])
                    np.testing.assert_array_equal(rgb[0],previous[1])
                previous = j[-1],rgb[-1]
                total = total+np.array(step["loss"])
                assert step["winner"]==total.argmin()
                tick = step["tick"]
        e = error(center(r["actual"],BLOCK),center(r["goal"],BLOCK))
        np.testing.assert_allclose(e,r["error"])
        assert r["success"]==bool((e<=[7,7]).all() and r["lift_mm"]<10 and r["home_rad"]<.01)
        stats.append([*e,*overlap(r["actual"],r["goal"]),r["success"],tick/1000])
        print(r["tag"],np.round(stats[-1],3),r.get("stop",""))
    print("mean mm deg IoU IoP success seconds",np.mean(stats,0).round(4))


if __name__=="__main__":
    audit(Path(sys.argv[1]))
