"""Frozen room appearance, differentiable ball translation. Run in interactive-gs cwd."""
import base64
import contextlib
import json
from pathlib import Path
import sys
import time
import zlib

import numpy as np
import torch

from room_cases import W,H,CASES,TARGET,N


def send(**result):
    print(json.dumps(result,allow_nan=False),flush=True,file=sys.__stdout__)


def loss(delta):
    # Profile differences remain informative when the silhouettes don't overlap.
    total = 0.
    for axis in (0,1):
        acc = (delta.sum(dim=axis)/512).cumsum(0)
        total += (acc-.5*acc[-1:]).square().mean()
    return total + 10*delta.square().mean()


def serve():
    from gsplat import rasterization
    sys.path.insert(0,str(Path.cwd()))
    from scene import OBJECTS,camera

    fields = [torch.load('outputs/'+key+'.pt',weights_only=True)
              for key in ['empty','obj1','obj2','obj3','obj4','obj5']]
    x,q,s,o,c,ids = [torch.cat(a).cuda() for a in zip(*fields)]
    origin = x.new_tensor([[0.,0.,0.]]+[obj['pos'] for obj in OBJECTS])
    static = ids!=3
    x = x+origin[ids]
    fixed,ball = x[static],x[~static]-origin[3]
    order = torch.cat((torch.where(static)[0],torch.where(~static)[0]))
    q,s,o,c = [a[order] for a in (q,s,o,c)]
    send(total=len(x),ball=len(ball))
    ref = None
    for line in sys.stdin:
        msg = json.loads(line)
        if 'target' in msg:
            buf = zlib.decompress(base64.b64decode(msg['target']))
            rgb = np.frombuffer(buf,np.uint8).reshape(N,H,W,3)
            ref = x.new_tensor(rgb)/255.
            send(count=len(ref))
            continue
        V,K = camera(CASES[msg['case']][1],TARGET,W,H)
        V,K = x.new_tensor(V)[None],x.new_tensor(K)[None]

        def render(center):
            means = torch.cat((fixed,ball+center))
            image,_,_ = rasterization(means,q,s,o,c,V,K,W,H,packed=False,near_plane=.04)
            return image[0]

        poses = x.new_tensor(msg['centers'])
        if msg.get('render'):
            torch.cuda.synchronize()
            t = time.perf_counter()
            video = torch.stack([render(center) for center in poses])
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-t
            raw = (video.clamp(0,1)*255).round().byte().cpu().numpy().tobytes()
            send(rgb=base64.b64encode(zlib.compress(raw,1)).decode(),seconds=elapsed)
        else:
            # Frame zero is independent of every fitted parameter.
            residual0 = render(poses[0])-ref[0]
            grads, losses = [], []
            for i,center in enumerate(poses):
                center = center.detach().requires_grad_()
                value = loss(render(center)-ref[i]-residual0)/len(poses)
                grads.append(torch.autograd.grad(value,center)[0])
                losses.append(value.detach())
            send(loss=torch.stack(losses).sum().item(),grad=torch.stack(grads).cpu().tolist())


if __name__ == '__main__':
    with contextlib.redirect_stdout(sys.stderr):
        serve()
