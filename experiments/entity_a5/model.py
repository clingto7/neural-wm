"""Frozen anonymous RGB-D Gaussian splats and an independently fitted contact field.
Cameras in Blender coordinates. Support is an effective height for a vertical probe.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
import torch

R=.016
FRAMES=np.arange(7,25)
Z=np.arange(560,1211)*.001

def project(p,M,pitch,shape):
    h,w=shape
    xyz=np.einsum('...i,ij->...j',p-M[:3,3],M[:3,:3])
    return xyz[...,0]/pitch+w/2-.5,h/2-.5-xyz[...,1]/pitch,-xyz[...,2]

def reconstruct(folder):
    cameras=[]
    samples=[]
    for angle in [72,32]:
        with np.load(folder/f'cam{angle}.npz') as raw:
            M,z,pitch=raw['matrix'],raw['depth'],float(raw['pitch'])
        h,w=z.shape
        y,x=np.indices((h,w))
        xyz=np.stack([(x+.5-w/2)*pitch,(h/2-y-.5)*pitch,-z],-1)
        p=np.einsum('...i,ji->...j',xyz,M[:3,:3])+M[:3,3]
        valid=np.isfinite(z)
        rgb=np.load(folder/f'color{angle}.npy')/255.
        samples.append(np.column_stack([p[valid],rgb[valid]]))
        cameras.append((M,pitch,z.shape))
    cloud=np.random.default_rng(42).permutation(np.vstack(samples))
    views=[]
    for M,pitch,shape in cameras:
        u,v,d=project(cloud[:,:3],M,pitch,shape)
        i,j=np.rint(v).astype(int),np.rint(u).astype(int)
        good=(i>=0)&(i<shape[0])&(j>=0)&(j<shape[1])&(d>0)
        depth=np.full(shape,np.inf)
        np.minimum.at(depth,(i[good],j[good]),d[good])
        k=np.where(good)[0]
        k=k[d[k]<=depth[i[k],j[k]]+.002]
        rgba=np.zeros((*shape,4))
        np.add.at(rgba,(i[k],j[k]),np.column_stack([cloud[k,3:],np.ones(len(k))]))
        rgba=gaussian_filter(rgba,(.62,.62,0))
        color=rgba[:,:,:3]/np.maximum(rgba[:,:,3:],1e-8)
        views.append((M,pitch,depth,color))
    return cloud,views

def proxy(cloud,anchor):
    # Circular workspace prior. Use first release to select a local region only.
    xyz=cloud[:,:3]
    local=xyz[np.linalg.norm(xyz[:,:2]-anchor[:2],axis=1)<.17]
    bins,count=np.unique(np.round(local[:,2],3),return_counts=True)
    table=bins[count.argmax()]
    top=np.percentile(local[:,2],99.8)
    ridge=local[local[:,2]>top-.004]
    c=np.linalg.lstsq(np.c_[2*ridge[:,:2],np.ones(len(ridge))],
                      np.sum(ridge[:,:2]**2,axis=1),rcond=None)[0][:2]
    rad=np.percentile(np.linalg.norm(ridge[:,:2]-c,axis=1),95)
    return dict(center=c.tolist(),radius=float(rad),table=float(table),cap=float(top))

def query(cloud,xy,base):
    # Upright probe supported by the highest nearby observed surface sample.
    r2=np.sum((cloud[:,:2]-xy)**2,axis=1)
    k=r2<R**2
    return float((cloud[k,2]+np.sqrt(R**2-r2[k])).max()-R) if k.any() else base

def draw(view,release,z,strip=False):
    M,pitch,depth,bg=view
    xyz=np.broadcast_to(release,(len(z),3)).copy()
    xyz[:,2]=z
    u,v,d=project(xyz,M,pitch,depth.shape)
    low=max(0,int(u[0])-8) if strip else 0
    high=min(depth.shape[1],int(u[0])+10) if strip else depth.shape[1]
    y,x=np.ogrid[:depth.shape[0],low:high]
    r2=((x-u[:,None,None])*pitch)**2+((y-v[:,None,None])*pitch)**2
    alpha=np.clip((R-np.sqrt(r2))/pitch+.5,0,1)
    front=d[:,None,None]-np.sqrt(np.maximum(0,R**2-r2))
    alpha*=np.clip((depth[:,low:high]-front)/.002+.5,0,1)
    # Fixed probe appearance. No instance render pass.
    shade=np.clip(1.-.12*(y-v[:,None,None])*pitch/R,.55,1.15)
    ball=shade[...,None]*np.array([.53,.62,.87])
    delta=alpha[...,None]*(ball-bg[None,:,low:high])
    return delta,low,high

def cost(views,release,clip):
    # Precompute full-frame RGB MSE minus the constant static-scene residual.
    # A vertical model changes pixels only in this projected strip.
    result=[]
    for view,vid in zip(views,clip):
        delta,l,h=draw(view,release,Z,True)
        diff=(vid[1:,:,l:h]/255.-view[-1][None,:,l:h]).reshape(len(FRAMES),-1)
        d=delta.reshape(len(Z),-1)
        result.append((d*d).sum(1)[None,:]-2*np.einsum('ij,kj->ik',diff,d))
    return np.array(result)

def trajectory(start,h,e):
    # Analytic ballistic segments with repeated normal restitution.
    t=torch.as_tensor(FRAMES,dtype=torch.float64)/40
    t0=torch.sqrt(2*(start-h-R).clamp_min(.001)/9.81)
    z=start-4.905*t.square()
    elapsed=t0
    for j in range(1,13):
        v=9.81*t0*e**j
        dt=t-elapsed[...,None]
        z=torch.where(dt>=0,h[...,None]+R+dt*(v[...,None]-4.905*dt),z)
        elapsed=elapsed+2*v/9.81
    return torch.where(t>=elapsed[...,None],h[...,None]+R,z)

def loss(table,start,h,e):
    z=trajectory(start,h,e)
    idx=(1000*z-560).clamp(0,len(Z)-1.001)
    i=idx.long()
    t=torch.arange(len(FRAMES))
    a=table[t,i]
    return (a+(idx-i)*(table[t,i+1]-a)).mean(-1)

def infer(clips,heights):
    # Global initialization to traverse occlusion plateaus, then autograd on
    # sub-millimetre support height and restitution via RGB interpolation.
    h,e=torch.meshgrid(torch.as_tensor(heights,dtype=torch.float64),torch.linspace(.22,.96,75,dtype=torch.float64),indexing='ij')
    tables=[(torch.as_tensor(c),float(z)) for c,z in clips]
    def objective(h,e):
        return sum(loss(c,z,h,e) for c,z in tables)/len(tables)
    grid=objective(h,e)
    i,j=np.unravel_index(grid.argmin().item(),grid.shape)
    base=h[i,j]
    x=torch.zeros(2,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam([x],lr=.12)
    best=None
    for _ in range(36):
        height=base+(.002*x[0] if len(heights)>1 else 0)
        bounce=(e[i,j]+.01*x[1]).clamp(.15,.98)
        err=objective(height,bounce)
        record=tuple(float(v.detach()) for v in (err,height,bounce))
        if best is None or record[0]<best[0]:
            best=record
        opt.zero_grad()
        err.backward()
        opt.step()
    return best
