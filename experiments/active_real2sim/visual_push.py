"""Development controller. Upright, parallel object and goal, orange/cyan station palette."""
import numpy as np
from target_client import decode_camera
from acceptance import commands
from m35 import _path


def measure(frame,world,goal=False):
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
    if not np.isfinite(xy).all() or len(np.unique(u))<10:
        raise ValueError("insufficient edge support")
    # Top envelope per image column, robust against the arm covering the stem.
    cols,ids=np.unique(u,return_index=True)
    edge=xy[ids[2:-2]]
    slope,intercept=np.polyfit(edge[:,0],edge[:,1],1)
    yaw=np.arctan(slope)
    c,s=np.cos(yaw),np.sin(yaw)
    x=(xy[:,0].min()+xy[:,0].max())*.5
    upper=np.array([x,slope*x+intercept])
    anchor=np.array([(boxes[:,0].min()+boxes[:,3].max())/2,boxes[:,4].max()])
    return upper-np.array([[c,-s],[s,c]])@anchor,yaw


def predict(model,origin,path):
    import torch
    from inertial import rollout
    t=lambda x:torch.as_tensor(x,dtype=torch.float64)
    with torch.no_grad():
        xy,yaw=rollout(t(model['world']['boxes_m']),t([*origin,0]),t(path),model['belief']['values'])[-1]
    return np.r_[xy.numpy(),float(yaw)]


def initial(models,frame,previous=None):
    world=models[0]['world']
    origin,angle=measure(frame,world)
    if previous is None:
        goal,heading=measure(frame,world,True)
        angle=0.  # original upright reset
    else:
        goal,heading=np.asarray(previous['goal']),previous['heading']
    c,s=np.cos(angle),np.sin(angle)
    rot=np.array([[c,-s],[s,c]])
    base=min(world['boxes_m'],key=lambda x:x[1])
    contact=origin+rot@np.array([(base[0]+base[3])/2,base[1]-.012])
    delta=goal-origin
    if delta[1]<.04:
        raise ValueError("outside forward push regime")
    options=[]
    for dx in (-.008,-.004,0.,.004,.008):
        for dy in (-.009,0.,.009):
            a=contact+[dx,-.024]
            b=contact+[dx+delta[0]*.5,delta[1]+dy]
            if np.max(np.abs([a,b]))>.22:
                continue
            path=_path(commands(a.tolist(),b.tolist()),10)
            if previous is not None:
                path[:,:2]=(path[:,:2]-origin)@rot
                pred=np.stack([predict(m,[0.,0.],path) for m in models])
                pred[:,:2]=pred[:,:2]@rot.T+origin
                pred[:,2]+=angle
            else:
                pred=np.stack([predict(m,origin,path) for m in models])
            cost=np.linalg.norm(pred[:,:2]-goal,axis=1)+.16*abs(pred[:,2]-heading)
            options.append(dict(start=a.tolist(),end=b.tolist(),predictions=pred.tolist(),
                                cost_m=float(cost.mean())))
    best=min(options,key=lambda o:o['cost_m'])
    return dict(reobserved=previous is not None,yaw_rad=float(angle),origin=origin.tolist(),goal=goal.tolist(),heading=float(heading),options=options,selected=best)


def split(plan):
    a,b=[np.array(plan['selected'][k]) for k in ('start','end')]
    approach,_=commands(a.tolist(),b.tolist())
    if plan.get('reobserved'):
        approach['waypoints'][0]['steps']=650
    mid=a+.6*(b-a)
    return [approach,dict(op='trajectory',level='L1',waypoints=[dict(steps=1400,target=[*mid.tolist(),.029])])]


def finish(plan,frame,world):
    # Reobserve after the tool settles, while it remains down.
    here,yaw=measure(frame,world)
    mid=np.array(split(plan)[1]['waypoints'][0]['target'][:2])
    correction=np.asarray(plan['goal'])-here
    nominal=np.array(plan['selected']['end'])
    # Push laterally at the lower end to counter the observed rotation.
    lever=abs(min(box[1] for box in world['boxes_m']))
    end=mid+np.array([.30,1.])*correction
    end[0]+=lever*(plan['heading']-yaw)
    end=np.clip(nominal+np.clip(end-nominal,-.015,.015),-.22,.22)
    _,action=commands(plan['selected']['start'],end.tolist())
    action['waypoints'][0]['steps']=1050
    return action,dict(origin=here.tolist(),yaw_rad=float(yaw))


def lateral(plan,world):
    """Optional pre-push for the upright tabletop task. Stay clear of upper overhangs."""
    dx=plan['goal'][0]-plan['origin'][0]
    if abs(dx)<.012:
        return None
    sign=1 if dx>0 else -1
    boxes=np.asarray(world['boxes_m'])
    strip=boxes[boxes[:,1].argmin()]
    if strip[4]-strip[1]<.04:
        return None
    # Contact near the footprint centroid, at least 20 mm from either corner.
    y=plan['origin'][1]+np.clip(0.,strip[1]+.020,strip[4]-.020)
    contact=plan['origin'][0]+(strip[0] if sign>0 else strip[3])-sign*.012
    a,b=contact-sign*.016,contact+sign*min(.032,abs(dx))
    if max(abs(a),abs(b),abs(y))>.22:
        return None
    points=[(1550,a,.19),(1350,a,.029),(900,b,.029),(1400,b,.19)]
    path=[dict(steps=n,target=[float(x),float(y),z]) for n,x,z in points]
    path.append(dict(steps=1550,target=[0.,-.16,.19]))
    return dict(op='trajectory',level='L1',waypoints=path)
