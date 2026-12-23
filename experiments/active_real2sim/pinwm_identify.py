"""Independent Bullet identification from a single public RGB-D and FK sweep."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pybullet as p
from pybullet_utils.bullet_client import BulletClient

from target_client import decode_camera


def points(top):
    rgb, depth = decode_camera(top)
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    v, u = np.nonzero((r-b > 65) & (r-g > 24) & (depth > 0) & np.isfinite(depth))
    if len(u) < 80:
        raise ValueError("insufficient red pixels")
    T = np.array(top["world_T_camera"])
    xyz = np.stack((u+.5, v+.5, np.ones_like(u)), axis=1)*depth[v,u,None]
    return xyz @ np.linalg.inv(top["K"]).T @ T[:3,:3].T + T[:3,3]


def geometry(cloud):
    x, y, z = cloud.T
    xmin, xmax = np.quantile(x, [.005, .995])
    ymin, ymax = np.quantile(y, [.005, .995])
    w, length = xmax-xmin, ymax-ymin
    h = np.median(z)
    stem = np.ptp(np.quantile(x[y < ymin+length*.5], [.01,.99]))
    thickness = ymax-np.quantile(y[np.abs(x-x.mean())>.3*w], .01)
    if not (.01 < h < .09 and .01 < stem < w and .01 < thickness < length):
        raise ValueError("expected an upright red T")
    return dict(width=w, length=length, height=h, stem=stem, thickness=thickness)


def centers(shape):
    l, t = shape["length"], shape["thickness"]
    areas = np.array([shape["width"]*t, shape["stem"]*(l-t)])
    return np.average([(l-t)/2, -t/2], weights=areas)


def rotate(xy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c,-s],[s,c]]) @ xy


class Bullet:
    """Compound T with an offset mass center and a measured kinematic tool."""
    def __init__(self, shape):
        self.c = BulletClient(connection_mode=p.DIRECT)
        self.shape = shape
        self.centroid = centers(shape)

    def reset(self, start, config):
        c = self.c
        c.resetSimulation()
        c.setTimeStep(.005)
        c.setGravity(0, 0, -9.81)
        w, l, h, stem, t = [self.shape[k] for k in ("width","length","height","stem","thickness")]
        self.com = np.array([config["cx"], config["cy"]])
        base = np.asarray(start) + self.com
        plane = c.createMultiBody(0, c.createCollisionShape(p.GEOM_PLANE))
        body = c.createCollisionShapeArray(
            shapeTypes=[p.GEOM_BOX]*2, halfExtents=[[w/2,t/2,h/2],[stem/2,(l-t)/2,h/2]],
            collisionFramePositions=[[-self.com[0], y-self.com[1], 0.] for y in [(l-t)/2, -t/2]])
        self.obj = c.createMultiBody(config["mass"], body, basePosition=[*base,h/2])
        tip = c.createCollisionShape(p.GEOM_CYLINDER, radius=.013, height=.036)
        self.tip = c.createMultiBody(0, tip, basePosition=[0.,-.16,.19])
        for uid, mu in [(plane, config["table"]), (self.obj, 1.), (self.tip, config["tool"])]:
            c.changeDynamics(uid,-1,lateralFriction=mu,restitution=0.)

    def tick(self, previous, xyz):
        self.c.resetBasePositionAndOrientation(self.tip, previous, [0.,0.,0.,1.])
        self.c.resetBaseVelocity(self.tip, (xyz-previous)*200.)
        self.c.stepSimulation()

    def pose(self):
        pos, q = self.c.getBasePositionAndOrientation(self.obj)
        a = p.getEulerFromQuaternion(q)[2]
        return np.array(pos[:2])-rotate(self.com,a), a

    def close(self):
        self.c.disconnect()


def sweep(path):
    cameras, fk = {}, {}
    with path.open() as f:
        for index, line in enumerate(f):
            packet = json.loads(line)
            samples = packet["samples"] if "samples" in packet else {k:[packet[k]] for k in ("top","encoder")}
            for obs in samples["top"]:
                cameras[round(obs["time_s"]*100)] = obs
            for obs in samples["encoder"]:
                fk[round(obs["time_s"]*100)] = np.array(obs["world_T_tcp"])[:3,3]
    if index != 3 or sorted(fk) != list(range(max(fk)+1)):
        raise ValueError("expected complete 100 Hz public sweep")
    cloud = points(cameras[0])
    shape = geometry(cloud)
    start = cloud[:,:2].mean(0)-[0.,centers(shape)]
    samples = {}
    for i, cam in cameras.items():
        if i in fk and fk[i][2] > .14:
            samples[i] = points(cam)[:,:2].mean(0)
    if max(samples) < 400:
        raise ValueError("missing post-push observations")
    return shape, start, samples, np.array([fk[i] for i in sorted(fk)])


def identify(path):
    shape, start, samples, tip = sweep(path)
    world = Bullet(shape)
    trials = []
    try:
        for x,y,table,tool in itertools.product([0.,-.012,.012], [0.,.03,.06],
                                                [.25,.5,.75], [.25,.65]):
            cfg = dict(cx=x,cy=y,table=table,tool=tool,mass=.22)
            world.reset(start, cfg)
            errors = []
            for i in range(1,len(tip)):
                mid = .5*(tip[i-1]+tip[i])
                world.tick(tip[i-1],mid)
                world.tick(mid,tip[i])
                if i in samples:
                    center, yaw = world.pose()
                    xy = center+rotate([0.,world.centroid],yaw)
                    errors.append(np.linalg.norm(xy-samples[i]))
            trials.append(dict(config=cfg, mean_m=np.mean(errors), end_m=errors[-1]))
    finally:
        world.close()
    best = min(trials,key=lambda t:t["mean_m"])
    return dict(shape=shape, best=best, grid=trials, frames_cs=sorted(samples),
                duration_s=(len(tip)-1)*.01,
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = identify(args.stream)
    print(result["shape"], result["best"], result["duration_s"])
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
