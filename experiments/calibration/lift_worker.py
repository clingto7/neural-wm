"""Joint reconstruction. Return RGB, gradients, or a persistent local tabletop patch."""
import sys
import base64
import contextlib
import json
import zlib
import time
from pathlib import Path
import numpy as np
import torch
from room_cases import CASES, TARGET, LIFT, W, H, N, footprint
from room_worker import send, loss


def serve():
    sys.path.insert(0,str(Path.cwd()))
    from scene import OBJECTS,camera
    from gsplat import rasterization
    x,q,s,o,c,ids = [a.cuda() for a in torch.load('outputs/joint.pt',weights_only=True)]
    tensor = x.new_tensor
    origin = tensor([[0.,0.,0.]]+[obj['pos'] for obj in OBJECTS])
    x = x+origin[ids]
    local = (ids==0)&((x[:,2]-.72).abs()<.035)&((x[:,:2]-origin[4,:2]).norm(dim=1)<.105)
    order = torch.cat([torch.where(mask)[0] for mask in
                      [(ids!=3)&(ids!=4)&~local,ids==3,ids==4,local]])
    assert len(order)==len(ids)
    q,s,o,c = [a[order] for a in (q,s,o,c)]
    fixed,ball,cup,patch = x[order].split([int(((ids!=3)&(ids!=4)&~local).sum()),
        int((ids==3).sum()),int((ids==4).sum()),int(local.sum())])
    first = len(x)-len(patch)
    send(total=len(x),patch=len(patch))
    clouds = {'frozen':(patch,q,s,o,c)}
    for line in sys.stdin:
        msg = json.loads(line)
        if 'target' in msg:
            buf = zlib.decompress(base64.b64decode(msg['target']))
            ref = tensor(np.frombuffer(buf,np.uint8).reshape(N,H,W,3))/255
            send(count=N)
            continue
        eye = CASES[msg['case']][1]
        V,K = [tensor(a)[None] for a in camera(eye,TARGET,W,H)]
        poses = tensor(msg['centers'])

        def render(center,i,cloud):
            part,rot,scale,opacity,color = cloud
            means = torch.cat([fixed,ball-origin[3]+center,cup+tensor(LIFT)*min(i/8,1),part])
            return rasterization(means,rot,scale,opacity,color,V,K,W,H,packed=False,near_plane=.04)[0][0]

        mode = msg['mode']
        if msg.get('learn'):
            assert msg['case']=='train'
            part,rot,scale = patch,q,s
            color,alpha = c[first:],o[first:]
            if mode=='grow':
                uv = torch.cartesian_prod(*[torch.arange(-16,17,device=x.device)*.0055]*2)
                uv = uv[uv.norm(dim=1)<.081]
                n = len(uv)
                part = torch.cat([patch,torch.cat([uv,uv.new_zeros(n,1)],1)+tensor([.46,.2,.721])])
                rot = torch.cat([q,tensor([[1,0,0,0]]).repeat(n,1)])
                scale = torch.cat([s,tensor([[.005,.005,.001]]).repeat(n,1)])
                color = torch.cat([color,color.mean(0).repeat(n,1)])
                alpha = torch.cat([alpha,alpha.new_full((n,),.18)])
            a,h = [torch.logit(t,eps=1e-4).requires_grad_() for t in (alpha,color)]
            opt = torch.optim.Adam([a,h],lr=.08)
            mask = torch.as_tensor(footprint(eye,.105),device=x.device)
            def updated():
                return part,rot,scale,torch.cat([o[:first],a.sigmoid()]),torch.cat([c[:first],h.sigmoid()])
            for _ in range(60):
                opt.zero_grad()
                err = (render(poses[8],8,updated())-ref[8])[mask]
                err.abs().mean().backward()
                opt.step()
            clouds[mode] = tuple(t.detach() for t in updated())
            data = torch.cat([part,rot[first:],scale[first:],a.detach().sigmoid()[:,None],h.detach().sigmoid()],1)
            send(n=len(part),patch=base64.b64encode(data.cpu().numpy().tobytes()).decode())
            continue
        if msg.get('render'):
            torch.cuda.synchronize()
            t = time.perf_counter()
            video = torch.stack([render(center,i,clouds[mode]) for i,center in enumerate(poses)])
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-t
            raw = (video.clamp(0,1)*255).round().byte().cpu().numpy().tobytes()
            send(rgb=base64.b64encode(zlib.compress(raw,1)).decode(),seconds=elapsed)
        else:
            base = render(poses[0],0,clouds[mode])-ref[0]
            grads,values = [],[]
            for i,center in enumerate(poses):
                center = center.detach().requires_grad_()
                value = loss(render(center,i,clouds[mode])-ref[i]-base)/len(poses)
                grads.append(torch.autograd.grad(value,center)[0])
                values.append(value.detach())
            send(loss=torch.stack(values).sum().item(),grad=torch.stack(grads).cpu().tolist())


if __name__=='__main__':
    with contextlib.redirect_stdout(sys.stderr):
        serve()
