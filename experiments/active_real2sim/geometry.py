"""Planar two-box solids, in metres. Origin at stem x and footprint mid-y."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Solid:
    width: float
    length: float
    stem: float
    bar: float
    offset: float
    height: float

    def __post_init__(self):
        if not (self.width>self.stem>0 and self.length>self.bar>0 and self.height>0
                and 0<=self.offset<=(self.width-self.stem)/2):
            raise ValueError("invalid or unsupported two-box solid")


@dataclass
class MeshAsset:
    vertices: np.ndarray
    faces: np.ndarray
    boxes: np.ndarray  # xy centres and half extents, non-overlapping
    height: float

    @classmethod
    def load(cls, folder):
        with np.load(folder/"asset.npz",allow_pickle=False) as d:
            return cls(d["vertices"],d["faces"],d["boxes"],float(d["height"]))


def solid(shape):
    if isinstance(shape,Solid):
        return shape
    return Solid(.16,.16,.04,.04,{"T":0.,"L":.06}[shape],.04)


def surface(shape):
    if isinstance(shape,MeshAsset):
        return shape.vertices,shape.faces
    g = solid(shape)
    z,y,w,s = g.height/2,g.length/2,g.width/2,g.stem/2
    b,l,r = y-g.bar,g.offset-w,g.offset+w
    v = np.array([[-s,-y,z],[s,-y,z],[s,b,z],[-s,b,z],
                  [r,b,z],[r,y,z],[l,y,z],[l,b,z]])
    faces = [[0,1,2],[0,2,3],[3,2,6],[2,5,6],[2,4,5]]
    if l < -s-1e-10:
        faces.append([7,3,6])
    else:
        v = v[:7]
    return v, faces


def bar_x(shape):
    return solid(shape).offset
