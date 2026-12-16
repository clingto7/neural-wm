"""Private reference generation and evaluation. No instance or pose export to fit."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from model import X,PITCH,T,G,SIGMA


def worlds(first,n):
    rng = np.random.default_rng(first)
    # Paired one/two-body worlds. Total mass and friction match within each pair.
    p = np.column_stack((rng.uniform(.34,.58,n),rng.uniform(.16,.33,n),
                         rng.uniform(-.034,.034,n)))
    return np.repeat(p,2,axis=0),np.tile([False,True],n)


def trajectory(p,two,action,engine):
    mass,mu,c = p
    point,J = action
    f = (c+.1)/.2
    masses = mass*np.array([f,1-f] if two else [1.])
    hit = int(two and point>=c)
    if engine=='mj':
        return mujoco_track(masses,mu,c,hit,J)
    # Time-stepped reference, no closed-form integration.
    v = np.zeros(len(masses))
    v[hit] = J/masses[hit]
    if two and v[0]>v[1]:
        j = (v[0]-v[1])/(1/masses[0]+1/masses[1])
        v += np.array([-j,j])/masses
    speed = np.maximum(0,np.abs(v)-(np.arange(600)[:,None]+.5)*mu*G*.001)
    steps = np.cumsum(speed*np.sign(v)*.001,axis=0)
    return np.broadcast_to(np.vstack([np.zeros_like(v),steps[39::40]]),(16,2)).copy()


def mujoco_track(masses,mu,c,hit,J):
    import mujoco as mj
    bounds = [-.1,c,.1] if len(masses)>1 else [-.1,.1]
    bodies = ''
    for m,a,b in zip(masses,bounds,bounds[1:]):
        bodies += (f'<body pos="{(a+b)/2} 0 0"><joint type="slide" axis="1 0 0" '
                   f'frictionloss="{mu*m*G}" solreffriction=".001 1"/>'
                   f'<geom type="box" size="{(b-a)/2} .04 .03" mass="{m}" '
                   'solref=".001 1" solimp=".99 .999 .001"/></body>')
    model = mj.MjModel.from_xml_string('<mujoco><option timestep=".00025" gravity="0 0 0"/>'
                                      f'<worldbody>{bodies}</worldbody></mujoco>')
    data = mj.MjData(model)
    data.qvel[hit] = J/masses[hit]
    trace = [data.qpos.copy()]
    for _ in T[1:]:
        mj.mj_step(model,data,nstep=160)
        trace.append(data.qpos.copy())
    return np.broadcast_to(np.array(trace),(16,2)).copy()


def observe(private,actions,engine):
    rng = np.random.default_rng(744)
    z = .72+.06*(np.abs(X)<.1)
    rgb = np.where((z>.72)[:,None],[.94,.61,.27],[.18,.27,.34])
    lattice = np.column_stack((X,X*0,z,rgb,X*0+SIGMA))
    # Rasterize coverage at 8x resolution, sensor blur, noise and 8-bit quantization.
    sub = (np.arange(len(X)*8)-799.5)*PITCH/8
    videos,splats = [],[]
    for i,(p,two) in enumerate(zip(*private)):
        splats.append(np.random.default_rng(i//2).permutation(lattice))
        clips = []
        for act in actions:
            d = trajectory(p,two,act,engine)
            l,r = d.T[:,:,None]
            first = (sub>=l-.1)&(sub<l+p[2])
            second = (sub>=r+p[2])&(sub<r+.1)
            alpha = gaussian_filter1d((first|second).astype(float),6.4,axis=1)
            alpha = alpha.reshape(len(T),len(X),8).mean(2)
            image = [.18,.27,.34]+alpha[...,None]*np.array([.76,.34,-.07])
            clips.append(np.round(np.clip(image+rng.normal(0,.006,image.shape),0,1)*255)/255)
        videos.append(clips)
    return np.array(splats),np.array(videos)
