"""Private scene generator, reference RGB and independent MuJoCo runs."""
import numpy as np
import mujoco as mj
from physics import R,M0,CENTER,AXES,S,PIXEL,SIGMA

GRID = np.indices((3,2,2)).reshape(3,-1).T
X = (GRID-[1,.5,.5])*.05+CENTER
EDGES = np.linalg.norm(X[:,None]-X[None,:],axis=2)<.051
COLORS = np.random.default_rng(92).uniform(.24,.94,(len(X),3))

def world(seed,k):
    rng = np.random.default_rng(seed)
    # Random connected growth on an identical lattice, independent of actions.
    ids = np.full(len(X),-1)
    ids[rng.choice(len(X),k,replace=False)] = np.arange(k)
    while (ids<0).any():
        i,j = rng.choice(np.argwhere((ids[:,None]>=0)&EDGES&(ids[None,:]<0)))
        ids[j] = ids[i]
    mass = rng.uniform(.020,.046,k)
    return ids,mass

def inputs(seed):
    perm = np.random.default_rng(seed+3000).permutation(len(X))
    return np.column_stack((X,COLORS))[perm],perm

def actions(salt=0):
    # Fixed locations, independent of hidden grouping. Offset within each sphere.
    train = [0,11,2,9,5,6]
    test = [3,8,1,10,7,4]
    idx = train if salt==0 else test
    rng = np.random.default_rng(871+salt)
    offset = rng.uniform(-.006,.006,(len(idx),3))
    direction = X[idx]-CENTER
    direction += rng.normal(0,.019,direction.shape)
    direction /= np.linalg.norm(direction,axis=1,keepdims=True)
    return np.column_stack((X[idx]+offset,direction*(.018 if not salt else .023)))

def simulate(x,ids,masses,acts,frames=5):
    bodies = []
    for i in np.unique(ids):
        pts = x[ids==i]
        c = pts.mean(0)
        def vec(p):
            return ' '.join(map(str,p))
        geoms = ''.join(f'<geom type="sphere" size="{R}" pos="{vec(p-c)}" mass="{masses[i]}"/>'
                        for p in pts)
        bodies.append(f'<body pos="{vec(c)}"><freejoint/>{geoms}</body>')
    model = mj.MjModel.from_xml_string('<mujoco><option timestep=".001" integrator="RK4"/>'
        '<default><geom friction=".35 .002 .001" solref=".006 .8"/></default>'
        '<worldbody><geom type="plane" size="1 1 .01"/>'+''.join(bodies)+'</worldbody></mujoco>')
    order = np.concatenate([np.flatnonzero(ids==i) for i in np.unique(ids)]).argsort()+1
    data = mj.MjData(model)
    paths,contacts = [],[]
    for act in acts:
        mj.mj_resetData(model,data)
        mj.mj_forward(model,data)
        idx = np.argmin(np.linalg.norm(x-act[:3],axis=1))
        assert np.linalg.norm(x[idx]-act[:3])<R
        force = np.zeros(model.nv)
        mj.mj_applyFT(model,data,act[3:],np.zeros(3),act[:3],int(ids[idx])+1,force)
        mj.mj_solveM(model,data,data.qvel[None,:],force[None,:])
        points = []
        depth = 0.
        for f in range(frames):
            mj.mj_step(model,data,nstep=20)
            mj.mj_forward(model,data)
            points.append(data.geom_xpos[order].copy())
            if data.ncon:
                depth = max(depth,-data.contact.dist.min())
        paths.append(points)
        contacts.append(depth)
    return np.array(paths),np.array(contacts)

def video(path,seed):
    # Independent Gaussian projection and 8-bit RGB sensor noise.
    xy = np.einsum('atni,vdi->atvnd',path-CENTER,AXES)
    grid = (np.arange(S)-(S-1)/2)*PIXEL
    gauss = np.exp(-.5*((xy[...,None]-grid)/SIGMA)**2)
    light = np.einsum('...nh,...nw,nc->...hwc',gauss[...,1,:],gauss[...,0,:],COLORS,optimize=True)
    rgb = 1-np.exp(-light)
    rgb += np.random.default_rng(seed).normal(0,.004,rgb.shape)
    return np.round(rgb.clip(0,1)*255)/255
