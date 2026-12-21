"""One free T, two slide joints for the pusher. No object actuation."""
import numpy as np
import mujoco as mj
from geometry import MeshAsset, solid
from protocol import HZ, START


def model(mu, com_shift=(0., 0.), *, shape="T", configure=None):
    if not np.isfinite(mu) or mu <= 0:
        raise ValueError("expected positive table friction")
    if isinstance(shape, MeshAsset):
        z = shape.height/2
        boxes = shape.boxes
        names = [f"proxy{i}" for i in range(len(boxes))]
        areas = np.prod(boxes[:,2:],axis=1)
        masses = .28*areas/areas.sum()
    else:
        g = solid(shape)
        z = g.height/2
        names = ["bar","stem"]
        boxes = [(g.offset,(g.length-g.bar)/2,g.width/2,g.bar/2),
                 (0.,-g.bar/2,g.stem/2,(g.length-g.bar)/2)]
        fraction = g.width*g.bar/(g.width*g.bar+g.stem*(g.length-g.bar))
        masses = (.16,.12) if isinstance(shape,str) else (.28*fraction,.28*(1-fraction))
    collision = "".join(
        f'<geom name="{name}" type="box" pos="{x} {y} 0" size="{w} {h} {z}" '
        f'mass="{mass}" rgba=".9 .35 .1 1"/>'
        for name,(x,y,w,h),mass in zip(names,boxes,masses))
    pairs = "".join(
        f'<pair geom1="{a}" geom2="{b}" condim="3" friction="{f} {f}"/>'
        for a, f in (("table", mu), ("tip", .35)) for b in names
    )
    xml = f"""
    <mujoco>
      <option timestep="{1/HZ}" iterations="8" cone="pyramidal">
        <flag warmstart="disable"/>
      </option>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody>
        <camera name="top" pos="0 0 .8" fovy="50"/>
        <light pos="0 0 1" dir="0 0 -1" directional="true" castshadow="false"/>
        <geom name="table" type="plane" size=".6 .6 .01" rgba=".3 .3 .3 1"/>
        <body name="tool" pos="0 0 .025">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <geom name="tip" type="capsule" size=".012 .012" mass=".25" rgba=".1 .4 .9 1"/>
        </body>
        <body name="object" pos="0 0 {z}">
          <freejoint/>
          {collision}
        </body>
      </worldbody>
      <contact>{pairs}</contact>
    </mujoco>"""
    m = mj.MjModel.from_xml_string(xml if configure is None else configure(xml))
    # Translate the inertial origin relative to the nominal geometric centroid.
    # Mass, principal moments, body frame and both collision boxes stay fixed.
    if np.any(com_shift):
        m.body("object").ipos[:2] += np.asarray(com_shift, dtype=float)
        mj.mj_setConst(m, mj.MjData(m))
    return m


def initial(m, start=START):
    d = mj.MjData(m)
    d.qpos[:2] = start
    mj.mj_forward(m, d)
    return d


def drive(command, xy, velocity):
    return 1800. * (command - xy) - 40. * velocity


def floor_pairs(m):
    table = m.geom("table").id
    return np.flatnonzero((m.pair_geom1 == table) | (m.pair_geom2 == table))
