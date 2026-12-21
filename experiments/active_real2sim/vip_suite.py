"""M1.8 development trials with a shared generated shape and fresh scans."""
import argparse
import json
from pathlib import Path
import numpy as np
from vip_live import (run, actions, relative, paths, learn, deploy, rollout, planar,
                      center, BLOCK, path_for, scenes)


def scenario(index):
    w,f,p,_ = list(scenes(181))[index]
    return w,f,p,np.array([(50,65,-15),(-55,60,12),(42,-50,18)][index],float)


def align(root,source,trial):
    import cv2
    import trimesh
    from rgbd_solid import points
    from mesh_asset import register
    from geometry import MeshAsset
    with np.load(root/"views.npz") as views:
        clouds = list(points(views))
    cloud = np.vstack(clouds)
    top = cloud[abs(cloud[:,2]-np.quantile(cloud[:,2],.8))<.0006,:2]
    # Near-upright reset prior resolves the box's quarter-turn ambiguity.
    xy,_,angle = cv2.minAreaRect(top.astype(np.float32))
    a = np.radians((angle+45)%90-45)
    R = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    for c in clouds:
        c[:,:2] = (c[:,:2]-xy)@R
    base = MeshAsset.load(source)
    mesh = trimesh.Trimesh(base.vertices,base.faces,process=False)
    asset,info = register(mesh,clouds)
    if trial.track:
        from vip_tracker import template
        trial.reference = template(clouds,asset.height)
    info.update(scan_center=xy,scan_yaw=float(np.degrees(a)))
    (root/"registration.json").write_text(json.dumps(info))
    np.savez_compressed(root/"asset.npz",**vars(asset))
    return asset


def correct(obs,pose,height):
    # Only at rest with a clear view. Keep mesh orientation and height.
    im = obs.rgb[0].astype(float)
    y,x = np.where(im[:,:,0]-im[:,:,2]>65)
    cam = obs.camera_to_world
    ray = cam[:3,:3] @ np.linalg.solve(obs.K,[x.mean()+.5,y.mean()+.5,1.])
    xy = (cam[:3,3]+ray*(height-cam[2,3])/ray[2])[:2]
    q = pose.copy()
    q[:2] += xy-center(planar(q),BLOCK)[:2]/1000
    return q


# Local goal displacement in 15 mm, 15 mm, 10 degree units.
LIMIT = np.array([12.,12.,9.])
SCALE = 2


def residual(x,delta):
    a = np.radians(10*delta[...,2])
    u,v,w = np.moveaxis(x-delta,-1,0)
    return np.stack((np.cos(a)*u+np.sin(a)*v,-np.sin(a)*u+np.cos(a)*v,
                     (w+18)%36-18),axis=-1)


def costs(x,deltas,previous):
    from scipy.ndimage import map_coordinates
    next_x = residual(x,deltas)
    if previous is None:
        return (next_x**2).sum(-1)+.08
    idx = np.moveaxis((next_x+LIMIT)*SCALE,-1,0)
    return map_coordinates(previous,idx,order=1,mode="constant",cval=1e4)+.08


def values(deltas):
    """Two Bellman backups plus one online lookup for a three-push horizon."""
    grid = np.stack(np.meshgrid(*(np.arange(-r*SCALE,r*SCALE+1)/SCALE
                                  for r in LIMIT),indexing="ij"),axis=-1)
    V = []
    for _ in range(2):
        best = (grid**2).sum(-1)
        for d in deltas:
            np.minimum(best,costs(grid,d,V[-1] if V else None),out=best)
        V.append(best)
    return np.stack(V)


def rank(x,deltas,V,h):
    q = costs(x,deltas,None if h==1 else V[h-2])
    return [j for j in np.argsort(q) if q[j]<x@x]


def request(sims,ready,pose,goal,bank,belief,k,out,remote):
    refs,options = {},[]
    models = np.argsort(belief)[:3 if k else len(sims)]
    for i,ref in paths(sims[0],ready,pose,bank):
        pred = np.stack([center(planar(rollout(sims[j],pose,ref)[-1]),BLOCK) for j in models])
        angles = np.radians(pred[:,2])
        yaw = np.degrees(np.angle(np.exp(1j*angles).mean()))
        pred[:,2] = yaw+(pred[:,2]-yaw+180)%360-180
        refs[i] = ref
        options.append([i,*pred.mean(0).round(1),*pred.std(0).round(1)])
    if not refs:
        raise ValueError("no reachable actions")
    packet = dict(step=k,observed=center(planar(pose),BLOCK).round(1).tolist(),
                  goal=center(goal,BLOCK).round(1).tolist(),models=len(models),options=options)
    line = json.dumps(packet,allow_nan=False)
    (out/f"request-{k}.json").write_text(line)
    if remote:
        print("OBS "+line,flush=True)
        i = int(input())
        if i==-1:
            return None
    else:
        i = max(options,key=lambda r:np.linalg.norm(r[4:]/np.array([15,15,10])))[0]
    return i,refs[i]


class Trial:
    def __init__(self,index,mode,track=False):
        self.track = track
        self.index,self.mode = index,mode

    def choose(self,sims,ready,pose,goal,bank,belief,k,out):
        if not k or self.mode=="agent":
            return request(sims,ready,pose,goal,bank,belief,k,out,self.mode=="agent")
        if k==1:
            self.policy = learn(sims[belief.argmin()],ready,pose,bank,out)
            if self.mode=="dp":
                with np.load(out/"policy.npz") as p:
                    self.delta = p["samples"][:,0]
                self.V = values(self.delta)
                np.save(out/"values.npy",self.V)
        if self.mode=="linear":
            return deploy(sims[0],ready,pose,goal,bank,self.policy)
        for j in rank(relative(planar(pose),goal),self.delta,self.V,4-k):
            i = self.policy[0][j]
            try:
                return i,path_for(sims[0],ready,pose,bank[i])
            except ValueError:
                continue
        return None


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("path","asset","out"):
        p.add_argument(name,type=Path)
    p.add_argument("mode",choices=["dp","linear","agent"])
    p.add_argument("index",type=int,choices=range(3))
    p.add_argument("--track",action="store_true")
    a = p.parse_args()
    run(a.path,a.asset,a.out,None,a.mode=="agent",Trial(a.index,a.mode,a.track))
