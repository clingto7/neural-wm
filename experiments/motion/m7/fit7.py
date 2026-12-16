from scene7 import t,np,Path,sys,time,image,observe,worlds,UNIT,RATE,LOW,HIGH,FEEDBACK
SCHEDULES = ['joint','first','camera','physics']
STEPS = 18


def optimize(p,yaw,modes,obs,order,trace=False,steps=STEPS,freeze_camera=False,snapshots=None,robust=False):
    # Every schedule computes the same full RGB graph and VJP at every step.
    # first: frames at t=0 for first six steps, then physics only.
    # camera: camera first, then joint. physics: reverse of first.
    x = p.clone()
    m = t.zeros_like(x)
    v = t.zeros_like(x)
    count = t.zeros_like(x)
    features = []
    physics = t.zeros_like(x)
    physics[:,2:5] = 1.
    allowed = t.ones_like(x)
    allowed[:,47:] = modes[:,3:4]
    allowed[:,26:47] = modes[:,0:1]
    allowed[:,3] = modes[:,0]
    camera = t.zeros_like(x)
    camera[:,:2] = 1.
    if freeze_camera:
        allowed[:,:2] = 0.
    for i in range(steps):
        x.requires_grad_()
        e = image(x,yaw,modes)-obs
        penalty = .04*t.log1p(e.square()/.08**2) if robust else (e.square()+.04**2).sqrt()
        loss = penalty.mean((2,3,4))
        if trace and i==0:
            # Common pre-update probe, cached from the joint baseline.
            features.extend([loss.detach(),e.detach().abs().amax((2,3,4))])
        first = ((order==1)&(i<6))|((order==3)&(i>=12))
        l = t.where(first,loss[:,0],loss.mean(1)).sum()
        g = t.autograd.grad(l,x)[0]
        if trace and i==0:
            features.append((g*UNIT*1e4).asinh())
        x = x.detach()
        mask = t.where((order==1)[:,None],1-physics if i<6 else physics,allowed)
        if i<6:
            mask = t.where((order==2)[:,None],camera,mask)
        mask = t.where((order==3)[:,None],physics if i<12 else 1-physics,mask)*allowed
        count += mask
        m = .8*m+.2*g*mask
        v = .95*v+.05*g.square()*mask
        c = count.clamp_min(1)
        step = (m/(1-.8**c))/((v/(1-.95**c)).sqrt()+1.e-10)
        x = (x-RATE*step*mask*(1 if i<12 else .45)).clamp(LOW,HIGH)
        if snapshots is not None and i+1 in (18,36,72):
            snapshots.append(x.clone())
    return x,t.cat(features,1) if features else None


def candidates(batch):
    p,y,yaw,modes,stripe = batch
    obs = observe(y,yaw,modes,stripe)
    rows = []
    for i in range(4):
        z,f = optimize(p,yaw,modes,obs,t.full((len(p),),i),trace=i==0)
        if i==0:
            features = f
        rows.append(z)
    return t.stack(rows,1),features


if __name__=='__main__':
    data = worlds(16000,16,t.arange(16)%7)
    start = time.time()
    z,f = candidates(data)
    print(z.shape,f.shape,time.time()-start)
