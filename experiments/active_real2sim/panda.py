"""Simulation only: Panda velocity servos, instrumented rigid push tip."""
from functools import lru_cache
import hashlib
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from protocol import HZ, STEPS, SIZE, FRAMES, Motion, Episode, commands

XML_HASH = "6c3f63b32ddd35d2e0433c3f142f68050c5fb7f9c76426a860c1b6bafcbf3747"
HOME = np.array([0.,-.35,0.,-2.25,0.,1.9,np.pi/4])


def configure(xml, path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=XML_HASH:
        raise ValueError("unexpected ASID Panda revision")
    arm = ET.parse(path).getroot()
    root = ET.fromstring(xml)
    root.find("option").set("integrator","implicitfast")
    ET.SubElement(root,"compiler",angle="radian",meshdir=str(path.parent.resolve()/"mesh"))
    asset = ET.SubElement(root,"asset")
    asset.extend(arm.findall("asset/mesh"))
    world = root.find("worldbody")
    world.remove(world.find("body[@name='tool']"))
    base = arm.find("worldbody/body")
    base.set("pos","-.47 0 0")
    for j in base.iter("joint"):
        j.set("damping",str(max(.05,float(j.get("damping")))))
        j.set("armature",".05")
    for g in base.iter("geom"):
        material = g.attrib.pop("material")
        g.set("rgba",".68 .75 .82 1" if material=="panda_white" else ".13 .19 .26 1")
        if g.get("mesh")!="link0":
            g.set("contype","1")
    for g in world.iter("geom"):
        g.set("conaffinity","1")
    hand = base.find(".//body[@name='panda_hand']")
    tool = ET.SubElement(hand,"body",name="tool",pos="0 0 .18")
    ET.SubElement(tool,"geom",type="capsule",name="tip",size=".012 .012",mass=".12",
                  rgba=".1 .4 .9 1",contype="0",conaffinity="0")
    ET.SubElement(tool,"geom",type="cylinder",size=".009",fromto="0 0 -.13 0 0 -.01",
                  mass=".08",rgba=".16 .32 .55 1")
    ET.SubElement(tool,"site",name="tcp",size=".001",rgba="0 0 0 0")
    world.insert(0,base)
    # External observation and a wider inspection camera.
    world.find("camera").attrib.update(pos=".39 0 .73",xyaxes="0 1 0 -.73 0 .39")
    ET.SubElement(world,"camera",name="overview",pos=".72 -1.08 1.06",
                  xyaxes="1.08 .90 0 -.81 .972 1.9764",fovy="49")
    actuator = arm.find("actuator")
    for a,kv in zip(actuator,[100,110,90,90,25,25,18]):
        a.attrib.update(kv=str(kv),ctrlrange="-2.6 2.6",ctrllimited="true",forcelimited="true")
    root.append(actuator)
    return ET.tostring(root,encoding="unicode")


def ik(m,d,q,point):
    import mujoco as mj
    jac = np.empty((6,m.nv))
    desired = np.diag([1.,-1.,-1.])
    for _ in range(90):
        d.qpos[:7] = q
        mj.mj_forward(m,d)
        tcp = d.site("tcp")
        R = tcp.xmat.reshape(3,3)
        delta = np.r_[point-tcp.xpos,np.cross(R.T,desired.T).sum(0)/2]
        if np.linalg.norm(delta)<1e-6 and np.trace(R.T@desired)>2.99:
            return q
        mj.mj_jacSite(m,d,jac[:3],jac[3:],tcp.id)
        J = jac[:,:7]
        dq = J.T @ np.linalg.solve(J@J.T+.0001*np.eye(6),delta)
        q = np.clip(q+np.clip(dq,-.12,.12),m.jnt_range[:7,0]+.01,m.jnt_range[:7,1]-.01)
    raise ValueError(f"unreachable waypoint {point}, residual {delta}")


class Panda:
    def __init__(self,path,shape,theta):
        import mujoco as mj
        from scene import model
        self.m = model(theta[0],theta[1:],shape=shape,configure=lambda xml:configure(xml,path))
        self.ik_data = mj.MjData(self.m)
        self.d = mj.MjData(self.m)
        self.renderer = None
        self.wide = None
        assert self.m.nq==14 and self.m.nu==7 and self.m.joint(7).qposadr[0]==7

    def close(self):
        for renderer in (self.renderer,self.wide):
            if renderer is not None:
                renderer.close()

    @lru_cache(maxsize=256)
    def references(self,start,endpoint,duration,seed=None):
        m,d = self.m,self.ik_data
        q = ik(m,d,HOME,np.r_[start,.025]) if seed is None else np.asarray(seed)
        knots = [q]
        for xy in commands(start,(*endpoint,duration))[:duration]:
            q = ik(m,d,q,np.r_[xy,.025])
            knots.append(q)
        knots.extend([q]*(STEPS-duration))
        return np.stack(knots)

    def simulate(self,start,command,*,pose=None,joints=None,record=False,wide=False,
                 resume=False,initial_arm=None):
        import mujoco as mj
        m,d = self.m,self.d
        duration = int(np.flatnonzero(np.all(command==command[-1],axis=1))[0])+1
        if resume and (initial_arm is not None or pose is not None or joints is not None):
            raise ValueError("continuation cannot overwrite the target state")
        seed = tuple(d.qpos[:7]) if resume else (
            None if initial_arm is None else tuple(initial_arm[:7]))
        ref = self.references(tuple(start),tuple(command[-1]),duration,seed)
        rates = np.diff(ref,axis=0)*HZ
        if not resume:
            mj.mj_resetData(m,d)
            d.qpos[:7] = ref[0]
            if initial_arm is not None:
                d.qvel[:7] = initial_arm[7:]
        tick0 = int(round(d.time*HZ))
        if pose is not None:
            d.qpos[7:] = pose
        poses = np.empty((STEPS+1,7))
        if record:
            qlog = np.empty((STEPS+1,14))
            xyz = np.empty((STEPS+1,3))
            vel = np.empty_like(xyz)
            frames,overview = [],[]
            jac = np.empty((3,m.nv))
            unexpected = set()
            if self.renderer is None:
                self.renderer = mj.Renderer(m,height=SIZE,width=SIZE)
            if wide and self.wide is None:
                self.wide = mj.Renderer(m,height=480,width=640)
        for k in range(STEPS+1):
            if joints is not None:
                d.qpos[:7],d.qvel[:7] = joints[k,:7],joints[k,7:]
            poses[k] = d.qpos[7:]
            mj.mj_step1(m,d)
            if record:
                qlog[k,:7],qlog[k,7:] = d.qpos[:7],d.qvel[:7]
                xyz[k] = d.site("tcp").xpos
                mj.mj_jacSite(m,d,jac,None,d.site("tcp").id)
                vel[k] = jac@d.qvel
                for c in d.contact:
                    for idx in c.geom:
                        if m.geom_type[idx]==mj.mjtGeom.mjGEOM_MESH:
                            unexpected.add(m.body(m.geom_bodyid[idx]).name)
                if k%(FRAMES[1]-FRAMES[0])==0:
                    self.renderer.update_scene(d,camera="top")
                    frames.append(self.renderer.render().copy())
                    if wide:
                        self.wide.update_scene(d,camera="overview")
                        overview.append(self.wide.render().copy())
            if k<STEPS:
                d.ctrl[:] = np.clip(rates[k]+35*(ref[k]-d.qpos[:7]),-2.6,2.6)
                d.qfrc_applied[:7] = d.qfrc_bias[:7]
                mj.mj_step2(m,d)
        if not record:
            return poses
        f = SIZE/(2*np.tan(np.deg2rad(m.cam_fovy[0])/2))
        K = np.array([[f,0,SIZE/2],[0,f,SIZE/2],[0,0,1]])
        c2w = np.eye(4)
        c2w[:3,:3] = d.cam_xmat[0].reshape(3,3) @ np.diag([1,-1,-1])
        c2w[:3,3] = d.cam_xpos[0]
        clip = Episode(Motion(tick0+np.arange(STEPS+1),command,xyz[:,:2],vel[:,:2]),
                       np.stack(frames),K,c2w)
        tracking = np.linalg.norm(command-xyz[1:,:2],axis=1)
        audit = dict(rms_mm=float(1000*np.sqrt(np.mean(tracking**2))),
                     peak_mm=float(1000*tracking.max()),z_mm=(1000*xyz[:,2].min()).item(),
                     limit_margin=float(np.minimum(qlog[:,:7]-m.jnt_range[:7,0],
                                                   m.jnt_range[:7,1]-qlog[:,:7]).min()),
                     link_contacts=sorted(unexpected))
        return clip,poses,qlog,xyz,audit,overview
