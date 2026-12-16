"""One CUDA worker. Receives poses or decoded RGB, never physics parameters."""
import base64
import json
import sys
import zlib

import numpy as np
import torch
import torch.nn.functional as F
import trimesh

WIDTH, HEIGHT = 384, 192


def transform(q, vertices):
    v = vertices[None].expand(len(q), -1, -1)
    w, u = q[:, None, 3:4], q[:, None, 4:7].expand_as(v)
    r = 2*torch.cross(u, v, dim=-1)
    return q[:, None, :3] + v + w*r + torch.cross(u, r, dim=-1)


def motion_loss(delta):
    """Match changes from frame zero using cumulative row/column RGB profiles."""
    motion = delta - delta[:1]
    total = 0.
    for axis in (2,3):
        profile = motion.sum(dim=axis)/128
        cumulative = profile.cumsum(-1)
        # Subtract half the net flux to treat both boundaries symmetrically.
        total += (cumulative - .5*cumulative[..., -1:]).square().mean()
    return total*100


class Scene:
    def __init__(self):
        import nvdiffrast.torch as dr
        self.dr = dr
        self.ctx = dr.RasterizeCudaContext()
        box = trimesh.creation.box(extents=(.4,.3,.1))
        ball = trimesh.creation.icosphere(subdivisions=2, radius=.08)
        self.box = torch.tensor(box.vertices, dtype=torch.float32, device='cuda')
        self.ball = torch.tensor(ball.vertices, dtype=torch.float32, device='cuda')
        faces = np.vstack((box.faces, ball.faces+len(box.vertices)))
        self.faces = torch.tensor(faces, dtype=torch.int32, device='cuda')
        color = np.vstack(([.24,.60,.82]+box.vertices*[.6,.7,2.],
                           [.88,.52,.18]+ball.vertices*[-.8,-1.2,1.8]))
        self.color = torch.tensor(color, dtype=torch.float32, device='cuda')

    def __call__(self, q):
        pts = torch.cat((transform(q[:,:7],self.box), transform(q[:,7:],self.ball)), dim=1)
        x,y,z = pts.unbind(-1)
        v = torch.stack(((x-.75)/2.25, (.48*y+.877*z-.57)/1.125,
                         (.877*y-.48*z)/4, torch.ones_like(x)),dim=-1)
        rast,_ = self.dr.rasterize(self.ctx,v,self.faces,resolution=[HEIGHT,WIDTH])
        colors = self.color[None].expand(len(q),-1,-1).contiguous()
        rgb,_ = self.dr.interpolate(colors,rast,self.faces)
        return self.dr.antialias(rgb,rast,v,self.faces).flip(1)

    def evaluate(self, q, reference, motion=False):
        diff = (self(q)-reference).permute(0,3,1,2)
        loss = motion_loss(diff) if motion else 1000*sum(F.avg_pool2d(diff,k).square().mean() for k in (1,4,12,24))
        grad, = torch.autograd.grad(loss,q)
        return dict(loss=loss.item(), grad=grad.cpu().tolist())


def serve(scene):
    reference = None
    for line in sys.stdin:
        msg = json.loads(line)
        if 'video' in msg:
            buf = zlib.decompress(base64.b64decode(msg['video']))
            frames = np.frombuffer(buf,np.uint8).reshape(-1,HEIGHT,WIDTH,3)
            reference = torch.tensor(frames,device='cuda').float()/255
            result = dict(count=len(reference))
        else:
            q = torch.tensor(msg['q'],dtype=torch.float32,device='cuda')
            if msg.get('render'):
                buf = (scene(q).clamp(0,1)*255).round().byte().cpu().numpy().tobytes()
                result = dict(rgb=base64.b64encode(zlib.compress(buf,1)).decode())
            else:
                result = scene.evaluate(q.requires_grad_(),reference[:len(q)], msg.get("motion",False))
        print(json.dumps(result,allow_nan=False),flush=True)


if __name__ == '__main__':
    serve(Scene())
