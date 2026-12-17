"""6D: CUDA gsplat only. Stage boundaries use explicit, reusable Gaussian states."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from torch.nn.functional import normalize

CAL = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CAL),str(CAL/'direct')]
from spin_worker import rotate,multiply

SCHEDULES = {'physics':'P'*32, 'physical_first':'P'*32+'V'*32,
             'visual_first':'V'*32+'P'*32, 'blocks':('P'*8+'V'*8)*4,
             'joint32':'J'*32, 'joint64':'J'*64}
RATES = (.00024,.003,.008,.025,.025)


def camera(path,device):
    with np.load(path) as f:
        rgb = torch.as_tensor(f['rgb'],device=device,dtype=torch.float32)/255
        return rgb,tuple(torch.as_tensor(f[k],device=device,dtype=torch.float32)[None]
                         for k in ('V','K'))


def seed(path,device):
    with np.load(path) as f:
        x,q,s,o,c = [torch.as_tensor(f[k],device=device,dtype=torch.float32)
                     for k in ('xyz_m','quat_wxyz','scale_m','opacity','rgb')]
    return [x,q,s.log(),torch.logit(o,eps=.001),torch.logit(c,eps=.001)]


def fields(state):
    x,q,l,o,c = state
    return x,normalize(q),l.exp(),o.sigmoid(),c.sigmoid()


def place(x,q,ids,pose,start):
    r = normalize(pose[3:],dim=0)
    y,z = x.clone(),q.clone()
    y[ids] = rotate(r,x[ids]-start)+pose[:3]
    z[ids] = multiply(r,q[ids])
    return y,z


def render(state,cam,pose=None,binding=None):
    from gsplat import rasterization
    x,q,s,o,c = fields(state)
    if pose is not None:
        x,q = place(x,q,binding[0],pose,binding[1])
    rgb,(view,K) = cam
    h,w = rgb.shape[-3:-1]
    return rasterization(x,q,s,o,c,view,K,w,h,packed=False,near_plane=.04)[0][0]


def learnable(base,factor):
    state = [v.detach().clone().requires_grad_() for v in base]
    optimizer = torch.optim.Adam([dict(params=[v],lr=rate*factor)
                                  for v,rate in zip(state,RATES)],eps=1.e-12)
    return state,optimizer


@torch.no_grad()
def constrain(state,origin):
    x,q,l,_,_ = state
    x.copy_(origin[0]+(x-origin[0]).clamp(-.012,.012))
    q.copy_(normalize(q))
    l.copy_(torch.minimum(l,origin[2]+.85))


def save_state(path,state,log):
    torch.save(dict(state=[p.detach().cpu() for p in state],log=log),path)


def reconstruct(static,out):
    base = seed(static/'seed.npz','cuda')
    views = [camera(static/f'{i}.npz','cuda') for i in range(3)]
    state,opt = learnable(base,1.)
    rng = np.random.default_rng(135)
    log = []
    for step in range(600):
        if step%3==0:
            order = rng.permutation(3)
        if step==450:
            for g in opt.param_groups:
                g['lr'] *= .25
        i = int(order[step%3])
        opt.zero_grad(set_to_none=True)
        loss = (render(state,views[i])-views[i][0]).abs().mean()
        loss.backward()
        if not torch.isfinite(loss):
            raise FloatingPointError(step)
        log.append([i,loss.item()])
        opt.step()
        constrain(state,base)
    save_state(out/'reconstruction.pt',state,log)
    x,q,s,o,c = fields(state)
    np.savez_compressed(out/'anonymous.npz',**{
        k:t.detach().cpu().numpy() for k,t in zip(
            ('xyz_m','quat_wxyz','scale_m','opacity','rgb'),(x,q,s,o,c))})


def calibrate(root,out,initial):
    from dynamics import solver,START,DEFAULT
    run = solver()
    clip = camera(root/'control/clip.npz','cuda')
    with np.load(root/'control/membership.npz') as data:
        ids = torch.as_tensor(data['labels']>0,device='cuda')
    binding = ids,initial[0].new_tensor(START)
    action = json.loads((root/'control/action.json').read_text())
    static = [camera(root/f'static/{j}.npz','cuda') for j in range(3)]
    # Save the two shorter controls from the very same optimization trajectories.
    prefixes = {'physical_first':'physics', 'joint64':'joint32'}
    for name,schedule in SCHEDULES.items():
        if name in prefixes.values():
            continue
        state,visual_opt = learnable(initial,.25)
        scales = torch.tensor([.1,2.],dtype=torch.float64)
        delta = torch.zeros_like(scales,requires_grad=True)
        phys_opt = torch.optim.Adam([delta],lr=.065)
        count = 0
        log = []
        for phase in schedule:
            p = DEFAULT+(delta.detach()*scales).numpy()
            poses,jac = run(p,action)
            q = initial[0].new_tensor(poses,requires_grad=(phase!='V'))
            visual_opt.zero_grad(set_to_none=True)
            phys_opt.zero_grad(set_to_none=True)
            active = [x.detach() for x in state] if phase=='P' else state
            loss = 0.
            for f in range(14):
                term = (render(active,clip,q[f],binding)-clip[0][f]).square().mean()/14
                term.backward()
                loss += term.item()
            if phase!='V':
                grad = np.einsum('ijk,ij->k',jac,q.grad.cpu().numpy())
                delta.grad = torch.from_numpy(grad)*scales
                if phase=='P':
                    assert all(z.grad is None for z in state)
                if not torch.isfinite(delta.grad).all():
                    raise FloatingPointError(name,phase)
                phys_opt.step()
                with torch.no_grad():
                    delta.clamp_(-1.5,1.5)
            if phase!='P':
                view = static[count%3]
                anchor = (render(state,view)-view[0]).square().mean()
                if not torch.isfinite(anchor):
                    raise FloatingPointError(name,phase)
                anchor.backward()
                if phase=='V':
                    assert delta.grad is None and not q.requires_grad
                visual_opt.step()
                constrain(state,initial)
                count += 1
            if not np.isfinite(loss):
                raise FloatingPointError(name,phase)
            log.append([phase,*p.tolist(),loss])
            tag = name if len(log)==len(schedule) else prefixes.get(name)
            if tag and len(log)==len(SCHEDULES[tag]):
                assert schedule[:len(log)]==SCHEDULES[tag]
                params = DEFAULT+(delta.detach()*scales).numpy()
                save_state(out/f'{tag}.pt',state,log)
                (out/f'{tag}.json').write_text(json.dumps(params.tolist(),allow_nan=False))
                print(tag,params,flush=True)


@torch.no_grad()
def evaluate(root,out):
    from dynamics import solver,START
    run = solver()
    held = camera(root/'test/held.npz','cuda')
    ids = torch.as_tensor(np.load(root/'control/membership.npz')['labels']>0,device='cuda')
    report = {}
    base = seed(root/'static/seed.npz','cuda')
    for name in ('seed','start',*SCHEDULES):
        state = base if name=='seed' else torch.load(out/f'{name}.pt',weights_only=True,
                                                     map_location='cuda')['state']
        row = dict(held_mse=float((render(state,held)-held[0]).square().mean()))
        report[name] = row
        if name not in SCHEDULES:
            continue
        p = np.array(json.loads((out/f'{name}.json').read_text()))
        for clip in ('impulse','velocity','reverse'):
            action = json.loads((root/f'test/{clip}.json').read_text())
            poses,_ = run(p,action)
            other = camera(root/f'test/{clip}_other.npz','cuda')
            binding = ids,state[0].new_tensor(START)
            mae = np.mean([(render(state,other,t,binding)-other[0][i]).abs().mean().item()
                           for i,t in enumerate(state[0].new_tensor(poses))])
            with np.load(root/f'test/{clip}.npz') as data:
                assert data['hits'][0]>=13*32
                ref = data['poses'][0]
            row[clip] = dict(cm=float(100*np.linalg.norm(poses[:,:3]-ref[:,:3])/np.sqrt(len(ref))),
                             other_mae=float(255*mae))
    (out/'evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False))


def starts(state):
    yield 'clean',state
    # Apply one global color cast. No masks, geometry edits or new training views.
    rgb = state[4]
    yield 'tint',[*state[:4],rgb+rgb.new_tensor([.35,0.,-.35])]


if __name__ == '__main__':
    root,out = map(Path,sys.argv[1:])
    if not torch.cuda.is_available():
        raise SystemExit('CUDA and gsplat required. No substitute renderer.')
    import gsplat
    print(torch.__version__,gsplat.__version__,torch.cuda.get_device_name(),flush=True)
    out.mkdir()
    reconstruct(root/'static',out)
    checkpoint = torch.load(out/'reconstruction.pt',weights_only=True,map_location='cuda')
    assert len(checkpoint['log'])==600
    for case,initial in starts(checkpoint['state']):
        folder = out/case
        folder.mkdir()
        save_state(folder/'start.pt',initial,[])
        calibrate(root,folder,initial)
        evaluate(root,folder)
