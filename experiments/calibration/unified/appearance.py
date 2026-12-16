"""Resample 5C into local Gaussian surface kernels using only train video."""
from pathlib import Path
import subprocess,sys,json
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse import csr_matrix
from world import World
sys.path.insert(0,str(Path.home()/'ws/interactive-gs'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scene import camera
from room_cases import HOME,TARGET,W,H

def fit(video,poses,points):
    raw=subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(video),'-pix_fmt','rgb24','-f','rawvideo','-'])
    frames=np.frombuffer(raw,np.uint8).reshape(31,H,W,3)
    V,K=camera(HOME,TARGET,W,H)
    y,x=np.mgrid[:H,:W]
    rays=np.stack([x+.5,y+.5,np.ones_like(x)],2)@np.linalg.inv(K).T@V[:3,:3]
    rays/=np.linalg.norm(rays,axis=2,keepdims=True)
    loc,colors=[],[]
    for q,rgb in zip(poses,frames):
        v=q[:3]-HOME
        z=rays@v
        h2=.0865**2-np.dot(v,v)+z*z
        ok=h2>(.0865*.32)**2
        hit=(rays[ok]*(z[ok]-np.sqrt(h2[ok]))[:,None]-v)/.0865
        R=Rotation.from_quat(q[[4,5,6,3]]).as_matrix()
        loc.append(hit@R)
        colors.append(rgb[ok])
    samples=np.vstack(loc)
    c=np.vstack(colors).astype(float)
    dist,ids=cKDTree(points).query(samples,k=9)
    weights=np.exp(-.5*(dist/.036)**2)
    weights/=weights.sum(1,keepdims=True)
    A=csr_matrix((weights.ravel(),ids.ravel(),np.arange(0,weights.size+1,9)),shape=(len(c),len(points)))
    coverage=np.asarray(A.sum(0)).ravel()
    prior=np.broadcast_to(np.median(c,axis=0),(len(points),3)).copy()
    # Stabilize color estimates on partial views. Unseen points keep the median.
    out=prior.copy()
    for _ in range(10):
        diff=c-A@out
        out+=.85*(A.T@np.clip(diff,-36,36)+.18*(prior-out))/(coverage[:,None]+.18)
    return np.clip(out,0,255),int((coverage>.2).sum())

if __name__=='__main__':
    root=Path(sys.argv[1])
    world=World(root/'unified')
    i=np.arange(4096)+.5
    z=1-2*i/len(i)
    t=i*2.39996323
    r=np.sqrt(1-z*z)
    points=np.column_stack([r*np.cos(t),r*np.sin(t),z])
    initial,n0=fit(root/'spin/train-initial.mp4',np.load(root/'spin/train-initial.npy'),points)
    updated,n1=fit(root/'spin/train.mp4',world.trace(3,1,'throw'),points)
    print('observed',n0,n1)
    np.column_stack([points,initial,updated]).astype('<f4').tofile(world.path/'ball.bin')
