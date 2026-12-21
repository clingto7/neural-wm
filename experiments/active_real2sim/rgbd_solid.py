"""Fuse calibrated static views without shape IDs or target states."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import numpy as np
from geometry import Solid, surface


def points(data):
    inverse = np.linalg.inv(data["k"]).T
    views = [data[k] for k in ("rgb","depth","eye","camera")]
    if len(set(map(len,views)))!=1 or len(views[0])<2:
        raise ValueError("expected aligned multiview inputs")
    for rgb,z,o,R in zip(*views):
        # Optical depth along camera z. Reject mixed background pixels later.
        y,x = np.where((rgb[...,0].astype(float)-rgb[...,2]>65)&np.isfinite(z)&(z>0))
        rays = np.column_stack((x+.5,y+.5,np.ones(len(x))))
        xyz = o + np.einsum("ni,ij->nj",rays,inverse @ R)*z[y,x,None]
        if len(xyz)<100:
            raise ValueError("insufficient foreground")
        yield xyz


def recover(data):
    clouds = list(points(data))
    height = float(np.median([np.quantile(c[:,2],.8) for c in clouds]))
    tops = [c[np.abs(c[:,2]-height)<.0006,:2] for c in clouds]
    if min(map(len,tops))<100 or height<.005:
        raise ValueError("insufficient top face")
    x,y = np.concatenate(tops).T
    low,high = np.quantile(y,[.001,.999])
    def span(values):
        return np.quantile(values,[.001,.999])
    left,right = span(x)
    a,b = span(x[y<low+.3*(high-low)])
    outer = y[(x<a-.002)|(x>b+.002)]
    if not len(outer):
        raise ValueError("no horizontal overhang")
    join = np.quantile(outer,.001)
    offset = (left+right-a-b)/2
    if abs(left-a)<.0015:
        left = a
        offset = (right-b)/2
    elif abs(offset)<.0015:
        offset = 0.
    g = Solid(right-left,high-low,b-a,high-join,min(offset,(right-left-b+a)/2),height)
    pose = np.array([(a+b)/2,(high+low)/2,height/2,1.,0.,0.,0.])
    return g,pose,list(map(len,tops))


def closed_mesh(g):
    v,faces = surface(g)
    n = len(v)
    order = [0,1,2,4,5,6]+([7] if n==8 else [])+[3]
    triangles = faces + [[n+c,n+b,n+a] for a,b,c in faces]
    for a,b in zip(order,order[1:]+order[:1]):
        triangles.extend([[a,a+n,b+n],[a,b+n,b]])
    return np.vstack((v,v*[1,1,-1])),np.array(triangles)


def build(folder):
    with np.load(folder/"views.npz") as data:
        g,pose,counts = recover(data)
    print(g,pose,counts)
    with (folder/"solid.json").open("x") as f:
        json.dump(dict(solid=asdict(g),pose=pose.tolist(),top_samples=counts),f,allow_nan=False)
    v,faces = closed_mesh(g)
    with (folder/"metric.obj").open("x") as f:
        for p in v:
            print("v",*p,file=f)
        for t in faces:
            print("f",*(t+1),file=f)


if __name__=="__main__":
    for i in ("0","1"):
        build(Path(sys.argv[1])/i)
