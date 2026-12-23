"""Simulated wrist RGB-D scan of the common base, before the paired trials."""
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from m22_sensors import calibration
from panda import HOME, configure, ik
from vip_push import BLOCK, fixture


def rig(xml,path,weight,visible):
    root = ET.fromstring(fixture(configure(xml,path),weight,visible))
    hand = root.find(".//body[@name='panda_hand']")
    ET.SubElement(hand,"camera",name="wrist",pos="0 -.16 .01",
                  xyaxes="1 0 0 0 -1 0",fovy="57")
    ET.SubElement(root.find("worldbody"),"camera",name="ceiling",pos="0 0 .76",fovy="51")
    return ET.tostring(root,encoding="unicode")


def advance(m,d,a,b):
    import mujoco as mj
    d.ctrl[:] = np.clip(100*(b-a)+35*(a-d.qpos[:7]),-2.6,2.6)
    for _ in range(10):
        mj.mj_step1(m,d)
        d.qfrc_applied[:7] = d.qfrc_bias[:7]
        mj.mj_step2(m,d)


def scan(path,root):
    import mujoco as mj
    from scene import model
    root.mkdir(exist_ok=False)
    m = model(.3,shape=BLOCK,configure=lambda xml:rig(xml,path,"bottom",False))
    d,solver = mj.MjData(m),mj.MjData(m)
    q = ik(m,solver,HOME,[0,-.16,.19])
    d.qpos[:7] = q
    capture(m,d,q,root)


def capture(m,d,q,root):
    import mujoco as mj
    solver = mj.MjData(m)
    n = 480
    frames = []
    x = 0.
    with mj.Renderer(m,height=n,width=n) as renderer:
        for end in (0.,-.055,.055):
            for xi in np.linspace(x,end,1+round(abs(end-x)/.0005))[1:]:
                nxt = ik(m,solver,q,[xi,-.16,.19])
                advance(m,d,q,nxt)
                q = nxt
            x = end
            for _ in range(40):
                advance(m,d,q,q)
            mj.mj_forward(m,d)
            K,eye,R = calibration(m,d,"wrist",n)
            renderer.update_scene(d,camera="wrist")
            rgb = renderer.render().copy()
            renderer.enable_depth_rendering()
            depth = renderer.render().copy()
            renderer.disable_depth_rendering()
            frames.append((rgb,depth,eye,R,d.qpos[:7].copy(),round(d.time*1000)))
    rgb,depth,eye,R,joints,ticks = map(np.stack,zip(*frames))
    print("wrist",eye,ticks)
    np.savez_compressed(root/"views.npz",rgb=rgb,depth=depth,k=K,eye=eye,camera=R,
                        joints=joints,ticks=ticks)
    np.savez_compressed(root/"observations.npz",rgb=rgb[:1,None],depth=depth[0],
                        k=K,eye=eye[0],camera=R[0])
    return q


if __name__=="__main__":
    if sys.argv[1]=="scan":
        scan(Path(sys.argv[2]),Path(sys.argv[3]))
    elif sys.argv[1]=="build":
        from mesh_asset import build
        build(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        raise ValueError(sys.argv[1])
