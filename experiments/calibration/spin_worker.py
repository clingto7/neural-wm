"""One RGB objective, two derivative paths. No reference poses during fitting."""
import base64, contextlib, json, sys, zlib
from pathlib import Path
import numpy as np
import torch
from room_cases import TARGET,W,H,N
from spin_cases import SHOTS
from room_worker import send,loss


def rotate(r,p):
    w,u = r[:1],r[1:].expand_as(p)
    t = 2*torch.linalg.cross(u,p)
    return p+w*t+torch.linalg.cross(u,t)


def multiply(r,q):
    w,u = r[:1],r[1:].expand_as(q[:,1:])
    a,b = q[:,:1],q[:,1:]
    return torch.cat([w*a-(u*b).sum(1,keepdim=True),w*b+a*u+torch.linalg.cross(u,b)],1)


def pack(t):
    return base64.b64encode(zlib.compress(t.detach().cpu().numpy().tobytes(),1)).decode()


def serve():
    sys.path.insert(0,str(Path.cwd()))
    from scene import OBJECTS,camera
    from gsplat import rasterization
    x,q,s,o,c,ids = [a.cuda() for a in torch.load('outputs/joint.pt',weights_only=True)]
    tensor = x.new_tensor
    origin = tensor([[0.,0.,0.]]+[obj['pos'] for obj in OBJECTS])
    fixed,moving = ids!=3,ids==3
    bg,ball = x[fixed]+origin[ids[fixed]],x[moving]
    sg = torch.cat([s[fixed],s[moving]])
    qb,qm,ob,cb = q[fixed],q[moving],o[fixed],c[fixed]
    # Synthetic appearance error and partial loss of density in the local lower cap.
    rgb = c[moving]*tensor([.84,.85,.66])+tensor([.24,.06,.02])
    opacity = o[moving]*torch.where(ball[:,2]<-.04,.12,1.)
    start = torch.logit(torch.cat([rgb,opacity[:,None]],1),eps=1e-4)
    wide = '--wide' in sys.argv
    if wide:
        rgba0 = torch.cat([torch.logit(torch.cat([cb,ob[:,None]],1),eps=1e-6),start])
        start = torch.cat([rgba0,torch.cat([bg,ball]),sg.log(),torch.cat([qb,qm])],1)
    states = {'initial':start,'A':start}
    send(total=len(x),ball=len(ball),thin=int((ball[:,2]<-.04).sum()))
    for line in sys.stdin:
        msg = json.loads(line)
        if 'target' in msg:
            buf = zlib.decompress(base64.b64decode(msg['target']))
            ref = tensor(np.frombuffer(buf,np.uint8).reshape(N,H,W,3))/255
            send(count=N)
            continue
        mode = msg['mode']
        if 'reset' in msg:
            if wide:
                h = [part.clone().requires_grad_() for part in start.split([4,3,3,4],dim=1)]
                opt = torch.optim.Adam([dict(params=[t],lr=lr) for t,lr in zip(h,[.095,.00025,.012,.008])])
                send(ok=True)
                continue
            h = start.clone().requires_grad_()
            opt = torch.optim.Adam([h],lr=.095)
            send(ok=True)
            continue
        if 'save' in msg:
            if wide:
                states[mode] = torch.cat([a.detach() for a in h],1)
                delta = (states[mode]-start).abs()
                send(changed=int((delta.amax(1)>1e-6).sum()),bg_shift_mm=float(delta[:len(bg),4:7].norm(dim=1).mean()*1000))
                continue
            states[mode] = h.detach().clone()
            send(data=pack(states[mode]))
            continue
        eye = SHOTS[msg['case']][2]
        V,K = [tensor(t)[None] for t in camera(eye,TARGET,W,H)]
        poses = tensor(msg['poses'])

        def render(p,params):
            r = torch.nn.functional.normalize(p[3:],dim=0)
            if wide:
                rgba,xyz,ls,quat = params if isinstance(params,list) else params.split([4,3,3,4],1)
                n = len(bg)
                means = torch.cat([xyz[:n],rotate(r,xyz[n:])+p[:3]])
                rot = torch.cat([quat[:n],multiply(r,quat[n:])])
                rgba = rgba.sigmoid()
                return rasterization(means,rot,ls.exp(),rgba[:,3].contiguous(),rgba[:,:3].contiguous(),
                                     V,K,W,H,packed=False,near_plane=.04)[0][0]
            means = torch.cat([bg,rotate(r,ball)+p[:3]])
            rot = torch.cat([qb,multiply(r,qm)])
            rgba = params.sigmoid()
            alpha = torch.cat([ob,rgba[:,3]])
            color = torch.cat([cb,rgba[:,:3]])
            return rasterization(means,rot,sg,alpha,color,V,K,W,H,packed=False,near_plane=.04)[0][0]

        if msg.get('render'):
            video = torch.stack([render(p,states[mode]) for p in poses])
            send(rgb=pack((video.clamp(0,1)*255).round().byte()))
            continue
        assert msg['case']=='train'
        opt.zero_grad()
        poses.requires_grad_()
        # Accumulate the reference-frame derivative explicitly to bound peak VRAM.
        first = render(poses[0],h)-ref[0]
        anchor = first.detach().requires_grad_()
        values = []
        for i,p in enumerate(poses):
            err = render(p,h)-ref[i]
            value = (loss(err-anchor)+15*err.square().mean())/len(poses)
            value.backward()
            values.append(value.detach())
        first.backward(anchor.grad)
        dh = (sum(t.grad.norm() for t in h).item() if wide else h.grad.norm().item())
        if msg['edit']:
            opt.step()
        send(loss=torch.stack(values).sum().item(),grad=poses.grad.tolist(),appearance_grad=dh)


if __name__=='__main__':
    with contextlib.redirect_stdout(sys.stderr):
        serve()
