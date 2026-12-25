"""Private hybrid target. Bullet object contacts, common MuJoCo Panda and cameras."""
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from m23_trajectory import PandaPlant


def without_pairs(xml):
    root = ET.fromstring(xml)
    contact = root.find('contact')
    for pair in contact.findall('pair'):
        if pair.get('geom1') in ('table','tip') and pair.get('geom2') in ('bar','stem'):
            contact.remove(pair)
    return ET.tostring(root, encoding='unicode')


class BulletPlant(PandaPlant):
    """Couple at the 1 ms controller tick with explicit tool reaction."""
    def __init__(self, rig, friction):
        import pybullet as p
        super().__init__(rig)
        self.p = p
        self.cid = p.connect(p.DIRECT)
        self.friction = friction
        m = rig.model
        self.tip = m.geom('tip').id
        self.arm = m.body('tool').id
        b = m.body('object')
        self.com = b.ipos.copy()
        self.axes = np.empty(9)
        mj.mju_quat2Mat(self.axes,b.iquat)
        self.axes = self.axes.reshape(3,3)
        self.touching = False

    def call(self, operation, *args, **kwargs):
        return operation(*args,physicsClientId=self.cid,**kwargs)

    def reset(self):
        p, m, d = self.p, self.rig.model, self.rig.data
        self.call(p.resetSimulation)
        self.call(p.setGravity,0,0,-9.81)
        self.call(p.setTimeStep,self.dt)
        self.call(p.setPhysicsEngineParameter,numSolverIterations=50)
        table = m.geom('table')
        floor = self.call(p.createCollisionShape,p.GEOM_BOX,halfExtents=table.size)
        floor_id = self.call(p.createMultiBody,0,floor,basePosition=table.pos)
        self.call(p.changeDynamics,floor_id,-1,lateralFriction=self.friction)
        tip = m.geom('tip')
        capsule = self.call(p.createCollisionShape,p.GEOM_CAPSULE,
                            radius=tip.size[0],height=2*tip.size[1])
        self.tool = self.call(p.createMultiBody,0,capsule)
        self.call(p.changeDynamics,self.tool,-1,lateralFriction=.35)
        # Legacy fixtures include an invisible ballast. Only collision boxes
        # attached to the free body belong in the compound shape.
        pieces = [m.geom(i) for i in range(m.ngeom)
                  if m.geom_bodyid[i] == m.body("object").id
                  and m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX
                  and m.geom(i).name != "weight"]
        if not pieces or any(not np.allclose(g.quat, [1,0,0,0]) for g in pieces):
            raise ValueError("need body-axis collision boxes")
        shape = self.call(p.createCollisionShapeArray,shapeTypes=[p.GEOM_BOX]*len(pieces),
                          halfExtents=[g.size.tolist() for g in pieces],
                          collisionFramePositions=[g.pos.tolist() for g in pieces])
        b = m.body('object')
        self.obj = self.call(p.createMultiBody,b.mass[0],shape,
                             basePosition=d.qpos[7:10],baseOrientation=d.qpos[[11,12,13,10]],
                             baseInertialFramePosition=self.com,
                             baseInertialFrameOrientation=b.iquat[[1,2,3,0]])
        self.call(p.changeDynamics,self.obj,-1,lateralFriction=1.,linearDamping=0.,
                  angularDamping=0.,localInertiaDiagonal=b.inertia)
        self.touching = False

    def step(self, velocity):
        p, m, d = self.p, self.rig.model, self.rig.data
        twist = np.empty(6)
        mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_GEOM,self.tip,twist,0)
        quat = np.empty(4)
        mj.mju_mat2Quat(quat,d.geom_xmat[self.tip])
        self.call(p.resetBasePositionAndOrientation,self.tool,d.geom_xpos[self.tip],quat[[1,2,3,0]])
        self.call(p.resetBaseVelocity,self.tool,twist[3:],twist[:3])
        self.call(p.stepSimulation)
        contacts = self.call(p.getContactPoints,self.obj,self.tool)
        self.touching = any(row[8] <= 0 for row in contacts)
        reaction = d.xfrc_applied[self.arm]
        reaction[:] = 0.
        for row in contacts:
            f = -(np.asarray(row[7])*row[9]+np.asarray(row[11])*row[10]+np.asarray(row[13])*row[12])
            reaction[:3] += f
            reaction[3:] += np.cross(row[6]-d.xipos[self.arm],f)
        super().step(velocity)
        pos, q = self.call(p.getBasePositionAndOrientation,self.obj)
        v, omega = self.call(p.getBaseVelocity,self.obj)
        R = np.asarray(p.getMatrixFromQuaternion(q)).reshape(3,3) @ self.axes.T
        offset = R @ self.com
        d.qpos[7:10] = pos-offset
        mj.mju_mat2Quat(d.qpos[10:14],R.ravel())
        d.qvel[7:10] = v-np.cross(omega,offset)
        d.qvel[10:13] = R.T @ omega
        mj.mj_forward(m,d)

    def close(self):
        self.p.disconnect(self.cid)
