"""CPU differentiable splatting of isotropic RGB-D seeds. No motion-specific inputs."""
import ctypes as ct
import os
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
_splat = ct.CDLL(os.environ['WM_SPLAT']).splat
_splat.argtypes = [ct.c_int]*3+[ct.c_void_p]*5
_splat.restype = None


class Splat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, ids, h, w):
        if (points.dtype != torch.float64 or not points.is_contiguous()
                or points.device.type != 'cpu' or points.ndim != 2 or points.shape[1] != 7
                or ids.device.type != 'cpu' or ids.dtype != torch.int32
                or ids.ndim != 1 or not ids.is_contiguous()
                or (len(ids) and (ids.min() < 0 or ids.max() >= len(points)))):
            raise ValueError('Expected CPU double [N,7] and valid int32 point indices')
        out = points.new_zeros(h,w,3)
        _splat(len(ids),h,w,points.data_ptr(),ids.data_ptr(),out.data_ptr(),None,None)
        ctx.save_for_backward(points,ids,out)
        return out

    @staticmethod
    def backward(ctx, grad):
        points,ids,out = ctx.saved_tensors
        g = torch.zeros_like(points)
        grad = grad.contiguous()
        _splat(len(ids),*out.shape[:2],points.data_ptr(),ids.data_ptr(),out.data_ptr(),
               grad.data_ptr(),g.data_ptr())
        return g,None,None,None


class Scene:
    def __init__(self, asset, video, pitch=.05, down=4):
        with np.load(asset) as f:
            xyz = f['xyz_m']
            # Same voxel rule everywhere, including surfaces outside this view.
            _,self.keep = np.unique(np.floor(xyz/pitch), axis=0, return_index=True)
            self.x = torch.tensor(xyz[self.keep],dtype=torch.float64)
            self.color = torch.tensor(f['rgb'][self.keep],dtype=torch.float64)
            self.alpha = torch.tensor(f['opacity'][self.keep,None],dtype=torch.float64)
            self.scale = torch.full((len(self.x),1),pitch*.32)
        with np.load(video) as f:
            self.t = torch.tensor(f['t'])
            self.V = torch.tensor(f['V'])
            self.K = torch.tensor(f['K'][:2]/down)
            rgb = torch.tensor(f['rgb'],dtype=torch.float64)/255
            self.ref = torch.nn.functional.avg_pool2d(rgb.permute(0,3,1,2),down).permute(0,2,3,1)
        self.h,self.w = self.ref.shape[1:3]
        self.clear = self.color.mean(0)
        self.zero = self.render(self.x)

    def render(self, x, color=None):
        p = x @ self.V[:3,:3].T+self.V[:3,3]
        z = p[:,2:3].clamp_min(.04)
        uv = (p @ self.K.T)/z
        s = ((self.K[0,0]*self.scale/z).square()+.14).sqrt()
        values = torch.cat((uv,s,self.alpha,(self.color if color is None else color)-self.clear),dim=1)
        # Freeze depth order and culling within this derivative.
        with torch.no_grad():
            ok = ((p[:,2]>.04) & (uv[:,0]+4*s[:,0]>=0) & (uv[:,0]-4*s[:,0]<self.w)
                  & (uv[:,1]+4*s[:,0]>=0) & (uv[:,1]-4*s[:,0]<self.h))
            vis = torch.where(ok)[0]
            ids = vis[p[vis,2].argsort(stable=True)].int()
        return Splat.apply(values,ids,self.h,self.w)+self.clear

    def residual(self, x, frame):
        return (self.render(x)-self.zero)-(self.ref[frame]-self.ref[0])
