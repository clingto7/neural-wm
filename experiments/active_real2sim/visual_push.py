"""Development controller. Upright, parallel object and goal, orange/cyan station palette."""
import numpy as np
from target_client import decode_camera
from acceptance import commands
from m35 import _path


def locate(frame,world,goal=False):
    """Align the top edge of the reconstructed footprint in the marked table frame."""
    rgb,_=decode_camera(frame)
    r,g,b=rgb.astype(float).transpose(2,0,1)
    mask=((g-r>45)&(b-r>45)) if goal else ((r-b>70)&(r-g>15))
    v,u=np.nonzero(mask)
    if len(u)<30:
        raise ValueError('missing colour support')
    boxes=np.asarray(world['boxes_m'])
    h=0 if goal else np.median(boxes[:,5])
    T=np.asarray(frame['world_T_camera'])
    rays=np.einsum('ni,ji,kj->nk',np.column_stack((u,v,np.ones_like(u))),np.linalg.inv(frame['K']),T[:3,:3])
    xy=T[:2,3]+rays[:,:2]*((h-T[2,3])/rays[:,2:3])
    lo,hi=np.quantile(xy,[.01,.99],axis=0)
    return np.array([(lo[0]+hi[0]-boxes[:,0].min()-boxes[:,3].max())/2,hi[1]-boxes[:,4].max()])


def predict(model,origin,path):
    import torch
    from inertial import rollout
    t=lambda x:torch.as_tensor(x,dtype=torch.float64)
    with torch.no_grad():
        xy,yaw=rollout(t(model['world']['boxes_m']),t([*origin,0]),t(path),model['belief']['values'])[-1]
    return np.r_[xy.numpy(),float(yaw)]


def initial(models,frame):
    world=models[0]['world']
    origin=locate(frame,world)
    goal=locate(frame,world,True)
    base=min(world['boxes_m'],key=lambda x:x[1])
    contact=origin+[(base[0]+base[3])/2,base[1]-.012]
    delta=goal-origin
    if delta[1]<.04:
        raise ValueError("outside forward push regime")
    options=[]
    for dx in (-.008,0.,.008):
        for dy in (-.009,0.,.009):
            a=contact+[dx,-.024]
            b=contact+[dx+delta[0]*.5,delta[1]+dy]
            if np.max(np.abs([a,b]))>.22:
                continue
            path=_path(commands(a.tolist(),b.tolist()),10)
            pred=np.stack([predict(m,origin,path) for m in models])
            cost=np.linalg.norm(pred[:,:2]-goal,axis=1)+.09*abs(pred[:,2])
            options.append(dict(start=a.tolist(),end=b.tolist(),predictions=pred.tolist(),
                                cost_m=float(cost.mean())))
    best=min(options,key=lambda o:o['cost_m'])
    return dict(origin=origin.tolist(),goal=goal.tolist(),options=options,selected=best)


def split(plan):
    a,b=[np.array(plan['selected'][k]) for k in ('start','end')]
    approach,_=commands(a.tolist(),b.tolist())
    mid=a+.6*(b-a)
    return [approach,dict(op='trajectory',level='L1',waypoints=[dict(steps=1400,target=[*mid.tolist(),.029])])]


def finish(plan,frame,world):
    # Reobserve after the tool settles, while it remains down.
    here=locate(frame,world)
    mid=np.array(split(plan)[1]['waypoints'][0]['target'][:2])
    correction=np.asarray(plan['goal'])-here
    nominal=np.array(plan['selected']['end'])
    end=mid+np.array([.45,1.])*correction
    end=np.clip(nominal+np.clip(end-nominal,-.015,.015),-.22,.22)
    _,action=commands(plan['selected']['start'],end.tolist())
    action['waypoints'][0]['steps']=1050
    return action,here.tolist()
