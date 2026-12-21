"""VIP-inspired paired fixture, not the AP-SysID benchmark or estimator."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from geometry import Solid, solid
from panda import HOME, configure, ik
from push_task import error, planar

BLOCK = Solid(.20,.20,.05,.05,0.,.04)
WEIGHTS = {"left":(-.085,.075),"right":(.085,.075),"bottom":(0.,-.085)}
DT = .001
GOAL = np.array([0.,120.,0.])  # body origin, mm, deg


def center(pose, shape):
    g = solid(shape)
    f = g.width*g.bar/(g.width*g.bar+g.stem*(g.length-g.bar))
    offset = np.array([g.offset*f,(g.length*f-g.bar)/2])*1000
    a = np.radians(pose[2])
    c,s = np.cos(a),np.sin(a)
    return np.asarray(pose)+np.r_[np.array([[c,-s],[s,c]])@offset,0.]


def rescore(path):
    from multi_push import validate, MODES
    rows = list(map(json.loads,path.read_text().splitlines()))
    validate(rows)
    for mode in MODES:
        tasks = [(r["shape"],t) for r in rows for t in r["tasks"] if t["mode"]==mode]
        for frame in ("origin","area"):
            def convert(p,g):
                return center(p,g) if frame=="area" else np.asarray(p)
            e = np.stack([error(convert(t["actual"],g),convert(t["goal"],g)) for g,t in tasks])
            print(mode,frame,len(e),*((e<=tol).all(1).sum() for tol in ([7,7],[15,10])),
                  (e<[30,20]).all(1).sum())


def fixture(xml,location,visible):
    root = ET.fromstring(xml)
    root.find("option").attrib.update(timestep=str(DT),cone="elliptic")
    obj = root.find(".//body[@name='object']")
    for geom in obj.findall("geom"):
        geom.set("mass",str(float(geom.get("mass"))/2))
    x,y = WEIGHTS[location] if isinstance(location,str) else location
    ET.SubElement(obj,"geom",type="box",name="weight",size=".015 .015 .0075",
                  pos=f"{x} {y} .0275",mass=".125",contype="0",conaffinity="0",
                  rgba=f".1 .85 .4 {int(visible)}")
    table = root.find(".//geom[@name='table']")
    table.attrib.update(type="box",size=".35 .35 .02",pos="0 0 -.02")
    return ET.tostring(root,encoding="unicode")


def reference(m):
    """Raised ready pose, lower, push, raise, return above start, settle."""
    import mujoco as mj
    d = mj.MjData(m)
    ready = np.array([0.,-.145,.125])
    waypoints = [ready,[0.,-.145,.025],[0.,.015,.025],[0.,.015,.125],ready]
    qs = [ik(m,d,HOME,ready)]
    for a,b,n in zip(waypoints,waypoints[1:],(200,320,200,320)):
        for p in np.linspace(a,b,n+1)[1:]:
            qs.append(ik(m,d,qs[-1],p))
    # Correct residual joint drift while raised.
    qs.extend(np.linspace(qs[-1],qs[0],51)[1:])
    qs.extend([qs[0]]*50)
    return np.array(qs)


def trial(m,ref):
    import mujoco as mj
    d = mj.MjData(m)
    d.qpos[:7] = ref[0]
    state,frames,tcp = [],[],[]
    with mj.Renderer(m,height=320,width=320) as render:
        for tick in range((len(ref)-1)*10+1):
            mj.mj_step1(m,d)
            state.append(d.qpos.copy())
            tcp.append(d.site("tcp").xpos.copy())
            if tick%100==0:
                render.update_scene(d,camera="top")
                frames.append(render.render().copy())
            if tick%10==0 and tick//10<len(ref)-1:
                k = tick//10
                d.ctrl[:] = np.clip(100*(ref[k+1]-ref[k])+35*(ref[k]-d.qpos[:7]),-2.6,2.6)
            d.qfrc_applied[:7] = d.qfrc_bias[:7]
            if tick<(len(ref)-1)*10:
                mj.mj_step2(m,d)
    return np.stack(state),np.stack(frames),np.stack(tcp)


def run(path,out):
    from scene import model
    out.mkdir(exist_ok=False)
    ref = None
    hidden = []
    results = []
    for location in WEIGHTS:
        pair = []
        for visible in (False,True):
            m = model(.30,shape=BLOCK,configure=lambda xml:fixture(configure(xml,path),location,visible))
            body = m.body("object")
            np.testing.assert_allclose(body.mass,.265)
            if ref is None:
                ref = reference(m)
            q,rgb,tcp = trial(m,ref)
            if not np.isfinite(q).all():
                raise ValueError("invalid state")
            pair.append((q,rgb,tcp))
            name = location+("-vis" if visible else "-hid")
            np.savez_compressed(out/(name+".npz"),rgb=rgb,frame_tick=np.arange(len(rgb))*100,
                                joints=q[:,:7],tcp=tcp,dt=DT)
        (q,hid,tcp),(other,vis,other_tcp) = pair
        np.testing.assert_array_equal(q,other)
        np.testing.assert_array_equal(tcp,other_tcp)
        if np.array_equal(hid[0],vis[0]):
            raise ValueError("invisible counterweight")
        hidden.append(hid[0])
        last = planar(q[-1,7:])
        e = error(center(last,BLOCK),center(GOAL,BLOCK))
        lift = 1000*(q[:,9].max()-q[0,9])
        home = np.max(np.abs(q[-1,:7]-ref[0]))
        row = dict(location=location,com_mm=(body.ipos*1000).tolist(),
                   inertia=body.inertia.tolist(),terminal=last.tolist(),error=e.tolist(),
                   lift_mm=float(lift),home_rad=float(home),
                   peak_m_s=float(np.linalg.norm(np.diff(tcp,axis=0),axis=1).max()/DT),
                   passed=bool(e[0]<=7 and e[1]<=7 and lift<10 and home<.01))
        print(row,flush=True)
        results.append(row)
    for image in hidden[1:]:
        np.testing.assert_array_equal(hidden[0],image)
    (out/"evaluation.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rescore",type=Path)
    p.add_argument("--arm",type=Path)
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    if args.rescore:
        rescore(args.rescore)
    if args.arm:
        run(args.arm,args.out)
