"""5G: versioned RGB-D support map + joint Gaussian cloud + ball/table contact."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
import cv2
import torch
from gsplat import rasterization

ROOT=Path.cwd()
CAL=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(CAL),str(CAL/'unified'),str(ROOT/'asset')]
from scene import camera
from world import World,ACTIONS
from room_cases import TARGET,W,H,N
from spin_cases import SHOTS
from spin_worker import rotate,multiply,loss
from support_map import learn,rectangles
from surfaces import obstacles,footprint,pixels

OUT=ROOT/'world-g'
DEFAULT=[110.,.006,9.81,40000.,.18]
# Intervention IDs, never a list of fixed prop positions.
BALL=3
REMOVED=(1,4)
ASSET=ROOT/'outputs/joint.pt'

def dump(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def cover(mask):
    # Extract the largest solid rectangle first to reduce artificial seams.
    left=mask.copy()
    H,W=mask.shape
    heights=np.zeros(W+1,int)
    best=0
    for i,row in enumerate(left):
        heights[:-1]=(heights[:-1]+1)*row
        stack=[]
        for j,h in enumerate(heights):
            a=j
            while stack and stack[-1][1]>h:
                a,k=stack.pop()
                if k*(j-a)>best:
                    best=k*(j-a)
                    top,bottom,x0,x1=i+1-int(k),i+1,a,j
            if h and (not stack or stack[-1][1]<h):stack.append((a,h))
    if best:
        assert left[top:bottom,x0:x1].all()
        left[top:bottom,x0:x1]=False
        yield ((x0+x1-W)*.0025,(H-top-bottom)*.0025,(x1-x0)*.0025,(bottom-top)*.0025)
    yield from rectangles(left)

def prepare():
    OUT.mkdir(exist_ok=True)
    maps=learn(ROOT/'support')
    versions=[]
    x,*_,ids=torch.load(ASSET,map_location='cpu',weights_only=True)
    # Legacy joint.pt stores local coordinates. Decode once at the input boundary.
    transforms=ASSET.with_name('origins.npy')
    if transforms.exists():
        origins=np.load(transforms,allow_pickle=False)
    else:
        from scene import OBJECTS
        origins=np.array([[0.,0.,0.]]+[obj['pos'] for obj in OBJECTS])
    if origins.shape!=(int(ids.max())+1,3) or int(ids.min())<0 or not np.isfinite(origins).all():
        raise ValueError('origins must contain one finite xyz transform per group')
    xyz=x.numpy()+origins[ids.numpy()]
    removed_xy=np.stack([np.median(xyz[ids.numpy()==g,:2],axis=0) for g in (*REMOVED,BALL)])
    i0,j0,valid=pixels(xyz,maps[0][0].shape)
    layer=np.zeros(len(xyz),bool)
    layer[valid]=footprint(maps[0][0])[i0[valid],j0[valid]]
    layer &= (xyz[:,2]>maps[0][1]-.079)&(xyz[:,2]<maps[0][1]+.035)&(ids.numpy()==0)
    np.savez_compressed(OUT/'layout.npz',layer=layer,origins=origins)
    for i,(mask,h) in enumerate(maps):
        z=np.load(f'support/z{i}.npy')
        boxes=[[x,y,h-.015,a,b,.015] for x,y,a,b in cover(mask)]
        props=obstacles(z,h,mask,removed_xy)
        f=np.load(f'support/map{i}.npz')
        # Serialize appearance and support in one portable scene directory.
        keep=f['support'][np.floor(110-f['xyz'][:,1]*200).astype(int),np.floor(190+f['xyz'][:,0]*200).astype(int)]
        np.savez_compressed(OUT/f'surface{i}.npz',xyz=f['xyz'][keep],rgb=f['rgb'][keep],sigma=f['sigma_m'])
        versions.append(dict(boxes=boxes,props=props,height=h,samples=int(keep.sum()),surface=f'surface{i}.npz'))
    dump(OUT/'geometry.json',versions)

def gpu(a):
    if isinstance(a,np.ndarray) and not a.flags.writeable:a=a.copy()
    return torch.as_tensor(a,dtype=torch.float32,device='cuda')

class Scene(World):
    def __init__(self,ready=False,asset=ASSET):
        self.maps=json.loads((OUT/'geometry.json').read_text())
        self.contacts=[DEFAULT,DEFAULT]
        self.path=OUT
        if ready:
            meta=json.loads((OUT/'manifest.json').read_text())
            self.contacts=meta['contacts']
            if meta['groups']['ball']!=BALL or tuple(meta['groups']['removed'])!=REMOVED:
                raise ValueError('incompatible intervention ids')
            for name,sha in meta['hashes'].items():
                if digest(OUT/name)!=sha:raise ValueError(name)
            asset=OUT/'joint.pt'
        x,q,s,o,c,ids=[a.cuda() for a in torch.load(asset,map_location='cpu',weights_only=True)]
        layout=np.load(OUT/'layout.npz')
        origin=gpu(layout['origins'])
        moving=ids==BALL
        self.ball=x[moving],q[moving],s[moving]
        xyz=x+origin[ids]
        use=~torch.isin(ids,ids.new_tensor([BALL,*REMOVED])) & ~torch.from_numpy(layout['layer']).cuda()
        self.groups=ids[use].unique().tolist()
        self.static=tuple(t[use] for t in (xyz,q,s,o,c))
        self.background={}
        rgb=c[moving]*gpu([.84,.85,.66])+gpu([.24,.06,.02])
        alpha=o[moving]*torch.where(x[moving,2]<-.04,.12,1.)
        self.prior=torch.logit(torch.cat([rgb,alpha[:,None]],1),eps=1e-4)
        self.fitted=torch.load(OUT/'visual.pt',map_location='cuda',weights_only=True) if ready else self.prior
        if ready and meta['schema']!='neural-wm/5g/1':raise ValueError('world version')
        self.counts=dict(joint=len(x),static=int(use.sum()),ball=int(moving.sum()))
        self.cams={}

    def cloud(self,stage):
        if stage not in self.background:
            f=np.load(OUT/self.maps[stage]['surface'])
            n=len(f['xyz'])
            surface=(gpu(f['xyz']),gpu([[1,0,0,0]]).repeat(n,1),
                     gpu([[float(f['sigma'])*1.24]*2+[.001]]).repeat(n,1),
                     gpu(np.full(n,.98)),gpu(f['rgb']))
            self.background[stage]=tuple(torch.cat(a) for a in zip(self.static,surface))
        return self.background[stage]

    def surface_indices(self,stage):
        if not hasattr(self,'indices'):self.indices={}
        if stage not in self.indices:
            def keys(i):
                xy=np.load(OUT/self.maps[i]['surface'])['xyz'][:,:2]
                return [tuple(x) for x in np.rint(xy*10000).astype(int)]
            index={k:i for i,k in enumerate(keys(3))}
            self.indices[stage]=torch.tensor([index[k] for k in keys(stage)],device='cuda')
        return self.indices[stage]

    def parameters(self):
        x,q,s,o,c=self.cloud(3)
        bx,bq,bs=self.ball
        bg=torch.logit(torch.cat([c,o[:,None]],1),eps=1e-6)
        return [torch.cat(a).detach().requires_grad_() for a in
                [(bg,self.prior),(x,bx),(s.log(),bs.log()),(q,bq)]]

    def appearance(self,ball,background):
        if ball==background:return self.fitted if ball else self.prior
        if not hasattr(self,'hybrid'):self.hybrid={}
        if ball not in self.hybrid:
            n=len(self.ball[0])
            self.hybrid[ball]=[torch.cat([a[:-n],b[-n:]]) for old,new in zip(self.parameters(),self.fitted)
                               for a,b in [(old.detach(),new) if ball else (new,old.detach())]]
        return self.hybrid[ball]

    def render(self,pose,rgba,stage=3,eye=SHOTS['train'][2],size=(W,H),target=TARGET,focal=.95):
        key=(tuple(eye),size,tuple(target),focal)
        if key not in self.cams:
            self.cams[key]=[gpu(a)[None] for a in camera(eye,target,*size,focal)]
        V,K=self.cams[key]
        x,q,s=self.ball
        bg=self.cloud(stage)
        if isinstance(rgba,(list,tuple)):
            color,means,logs,rot=rgba
            n=len(self.static[0])
            m=len(self.ball[0])
            # Bind surface updates by measured grid cell across observation versions.
            if stage!=3:
                ids=self.surface_indices(stage)
                def gather(t):
                    return torch.cat([t[:n],t[n:-m][ids],t[-m:]])
                color,means,logs,rot=map(gather,rgba)
            x,q,s=means[-m:],rot[-m:],logs[-m:].exp()
            a=color[:-m].sigmoid()
            bg=(means[:-m],rot[:-m],logs[:-m].exp(),a[:,3],a[:,:3])
            rgba=color[-m:]
        chunks=[bg]
        for idx,p in enumerate(pose.reshape(-1,7)):
            r=torch.nn.functional.normalize(p[3:],dim=0)
            color=rgba.sigmoid()
            scale=1.
            rgb=color[:,:3]
            if pose.numel()>7:
                scale=(.03 if pose.numel()==14 else .025)/.0865
                rgb=gpu([[.12,.42,.9],[.95,.36,.04],[.45,.25,.78],[.06,.7,.52]][idx])*(.6+.7*rgb.mean(1,keepdim=True))
            chunks.append((rotate(r,x)*scale+p[:3],multiply(r,q),s*scale,color[:,3],rgb))
        fields=[torch.cat(t).contiguous() for t in zip(*chunks)]
        return rasterization(*fields,V,K,*size,packed=False,near_plane=.04)[0][0]

def movie(name):
    cap=cv2.VideoCapture(f'{name}.mp4')
    result=[]
    while True:
        ok,img=cap.read()
        if not ok:break
        result.append(img[:,:,::-1])
    cap.release()
    assert len(result)==N
    return gpu(np.stack(result))/255

def gradient(scene,q,h,ref,geometry):
    # Accumulate exact first-frame derivative without retaining 31 rasterization graphs.
    pose=gpu(q).requires_grad_(True)
    base=scene.render(pose[0],h,geometry)-ref[0]
    anchor=base.detach().requires_grad_()
    values=[]
    for i,p in enumerate(pose):
        err=scene.render(p,h,geometry)-ref[i]
        value=(loss(err-anchor)+15*err.square().mean())/len(q)
        value.backward()
        values.append(value.detach())
    if base.requires_grad:base.backward(anchor.grad)
    return torch.stack(values).sum().item(),pose.grad.cpu().numpy()

def dynamics(scene):
    import jax
    import jax.numpy as jnp
    from mujoco import mjx
    assert jax.default_backend()=='gpu',jax.devices()
    # A single connected interior patch contains this release point.
    # Validate that all omitted contacts stay inactive over every solver tick.
    q,v=scene.reset(3,'throw')
    surface=scene.maps[3]
    boxes=[b for b in surface['boxes'] if all(abs(q[k]-b[k])<b[k+3] for k in (0,1))]
    if len(boxes)!=1:raise ValueError('release is not interior to a unique patch')
    other=np.array([b for b in surface['boxes'] if b!=boxes[0]]+surface['props'])
    patch=World.__new__(World)
    patch.contacts=scene.contacts
    patch.maps={3:dict(surface,boxes=boxes,props=[])}
    model=patch.model(3,0,'throw')
    base=mjx.put_model(model)
    init=mjx.make_data(base)
    def rollout(p):
        m=base.replace(pair_solref=base.pair_solref.at[:,1].set(-p[0]),
                       pair_friction=base.pair_friction.at[:,:2].set(p[1]))
        scale=p[4]/DEFAULT[4]
        m=m.replace(opt=m.opt.replace(gravity=m.opt.gravity.at[2].set(-p[2])),
                    pair_solref=m.pair_solref.at[:,0].set(-p[3]),
                    body_mass=m.body_mass*scale,body_inertia=m.body_inertia*scale,
                    body_subtreemass=m.body_subtreemass*scale,body_invweight0=m.body_invweight0/scale,
                    dof_invweight0=m.dof_invweight0/scale,dof_M0=m.dof_M0*scale)
        start=init.replace(qpos=jnp.array(q),qvel=jnp.array(v))
        def step(state,_):
            nxt=mjx.step(m,state)
            return nxt,nxt.qpos
        _,traj=jax.lax.scan(step,start,None,length=960)
        trace=jnp.vstack([start.qpos,traj])[::32]
        return trace,(trace,traj[:,:3])
    fn=jax.jit(jax.jacfwd(rollout,has_aux=True))
    def checked(p):
        j,(trace,xyz)=fn(p)
        pts=np.vstack([q[:3],np.asarray(xyz)])
        d=np.maximum(abs(pts[:,None]-other[None,:,:3])-other[None,:,3:],0.)
        clearance=float(np.linalg.norm(d,axis=2).min()-.0865)
        if not clearance>1e-4:raise RuntimeError('omitted contact possible')
        checked.minimum=min(checked.minimum,clearance)
        return j,trace
    checked.minimum=float('inf')
    return checked,str(jax.devices())

def fit(scene):
    ref=movie('train')
    fn,device=dynamics(scene)
    p=np.array(DEFAULT)
    history=[]
    start=time.monotonic()
    for frames,steps,lr in [(15,22,8.),(23,12,2.),(31,12,.6)]:
        m,v=np.zeros(5),np.zeros(5)
        for k in range(1,steps+1):
            j,q=map(np.asarray,fn(p))
            if not history:
                gap=float(np.max(abs(q-scene.trace(3,0,'throw'))))
                print('MJX',device,'vs native max gap',gap,'compile',time.monotonic()-start,flush=True)
                if gap>1e-3:raise RuntimeError('solver mismatch')
            value,gq=gradient(scene,q[:frames],scene.prior,ref,3)
            if not history:print('invalid jacobian, pose grad',np.isnan(j).sum(),np.isnan(gq).sum(),flush=True)
            g=np.einsum('ijk,ij->k',j[:frames],gq)
            history.append([frames,*p,value,*g])
            if not np.isfinite(history[-1]).all():raise ValueError(history[-1])
            m,v=.8*m+.2*g,.95*v+.05*g**2
            direction=(m/(1-.8**k))/(np.sqrt(v/(1-.95**k))+1e-10)
            p=np.clip(p-lr*np.array([1.,.00024,.004,100.,.002])*direction,[5.,.001,1,10000,.05],[180.,.3,15,90000,1])
            if k%5==1:print('contact',len(history),value,p,time.monotonic()-start,flush=True)
        dump(OUT/'physics.json',dict(steps=history,params=p.tolist(),device=device,initial_parity=gap,min_clearance_m=fn.minimum))
    scene.contacts[1]=p.tolist()
    j,q=map(np.asarray,fn(p))
    gap=float(np.max(abs(q-scene.trace(3,1,'throw'))))
    print('final parity',gap,flush=True)
    if gap>1e-3:raise RuntimeError('final solver mismatch')
    h=scene.parameters()
    before=[t.detach().clone() for t in h]
    opt=torch.optim.Adam([dict(params=[t],lr=lr) for t,lr in zip(h,[.095,.00025,.012,.008])])
    colors=[]
    for step in range(46):
        opt.zero_grad()
        value,_=gradient(scene,q,h,ref,3)
        norms=[float(t.grad.norm()) for t in h]
        if not np.isfinite([value,*norms]).all():raise ValueError(norms)
        colors.append([value,*norms])
        opt.step()
        if step%10==0:print('visual',step,colors[-1],flush=True)
    n,m=len(scene.static[0]),len(scene.ball[0])
    stats={}
    for name,sl in [('static',slice(0,n)),('surface',slice(n,-m)),('ball',slice(-m,None))]:
        changed=torch.stack([(a[sl]!=b[sl]).any(1) for a,b in zip(h,before)])
        stats[name]=dict(total=changed.shape[1],changed=int(changed.any(0).sum()),by_field=changed.sum(1).tolist())
    dump(OUT/'updates.json',stats)
    torch.save([t.detach().cpu() for t in h],OUT/'visual.pt')
    dump(OUT/'appearance.json',dict(steps=colors,final_parity=gap))
    import shutil
    shutil.copyfile(ASSET,OUT/'joint.pt')
    files=['visual.pt','layout.npz','updates.json','joint.pt','geometry.json']+[m['surface'] for m in scene.maps]
    manifest=dict(schema='neural-wm/5g/1',frame='world_xyz_z_up',units=['m','s','kg'],
            groups={'static':scene.groups,'ball':BALL,'removed':REMOVED},device=device,gpu=torch.cuda.get_device_name(),
            origins=np.load(OUT/'layout.npz')['origins'].tolist(),
            joint_fields=['xyz_local_m','quat_wxyz','scale_m','opacity','rgb','group_id'],
            calibration=dict(action='throw',frames=[0,30],fps=30,hz=960,radius_m=.0865,initial_mass_kg=.18,
                             parameter_fields=['damping','sliding_friction','gravity','stiffness','mass_kg'],actions=ACTIONS),
            contacts=scene.contacts,counts=scene.counts,hashes={f:digest(OUT/f) for f in files},
            input_hashes={str(f):digest(f) for f in [Path('train.mp4'),*sorted(Path('support').glob('rgb*.png')),*sorted(Path('support').glob('z*.npy'))]})
    dump(OUT/'manifest.json',manifest)
    print('saved',scene.contacts,scene.counts,colors[0],colors[-1],flush=True)

@torch.no_grad()
def evaluate(scene):
    results={}
    for case,(_,_,eye) in SHOTS.items():
        act={'train':'throw','side':'slow'}.get(case,case)
        assert ACTIONS[act]==SHOTS[case][:2]
        target=movie(case)
        ref=np.asarray(json.loads(Path(f'{case}.json').read_text()))
        V,K=camera(eye,TARGET,W,H)
        uvz=(ref[:,:3]@V[:3,:3].T+V[:3,3])@K.T
        y,x=np.ogrid[:H,:W]
        roi=torch.as_tensor(np.stack([((x+.5-u/z)**2+(y+.5-v/z)**2)<(.0865*K[0,0]/z)**2 for u,v,z in uvz]),device='cuda')
        row=results[case]={}
        clips=[target]
        for name,stage,fit,app in [('initial',0,0,0),('geometry',3,0,0),('physics',3,1,0),('final',3,1,1),('ball_replay',3,1,2)]:
            q=scene.trace(stage,fit,act)
            visual=scene.appearance(app>0,app==1)
            rgb=torch.stack([scene.render(p,visual,stage,eye) for p in gpu(q)]).clamp(0,1)
            err=(rgb-target).abs()*255
            row[name]=dict(cm=float(100*np.linalg.norm(q[:,:3]-ref[:,:3])/np.sqrt(N)),mae=err.mean().item(),
                           ball_mae=err[roi].mean().item())
            if app!=2:clips.append(rgb)
        data=(torch.cat(clips,dim=2)*255).round().byte().cpu().numpy()
        np.savez_compressed(OUT/f'{case}.npz',frames=data)
        print(case,row,flush=True)
    for i in range(4):
        q=scene.advance(i,1,'drop',ticks=480)['q']
        p=scene.advance(i,1,'pair',ticks=480)
        results[f'map{i}']=dict(held=[z>scene.maps[i]['height']-.03 for z in q[2::7]],pair_tick=p['hit'],offset=p['q'][7]-.22)
    dump(OUT/'evaluation.json',results)

if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='prepare':prepare()
    elif cmd=='train':fit(Scene())
    elif cmd=='evaluate':evaluate(Scene(True))
    elif cmd=='probe':
        class Probe(World):
            def __init__(self):
                self.maps=json.loads((OUT/'geometry.json').read_text())
                self.contacts=[DEFAULT,DEFAULT]
        model=Probe()
        fn,dev=dynamics(model)
        for p in [DEFAULT,[22.,.019,*DEFAULT[2:]]]:
            t=time.monotonic()
            j,q=map(np.asarray,fn(np.array(p)))
            model=Probe()
            model.contacts[1]=p
            print(dev,time.monotonic()-t,np.linalg.norm(j,axis=(0,1)),np.max(abs(q-model.trace(3,1,'throw'))))
    else:raise ValueError(cmd)
