"""Fit one move/stay logit per initially elevated Gaussian. No action outcome depth."""
import numpy as np
import torch
from torch.nn.functional import conv2d
from scipy import ndimage as ndi

def learn(g, pitch, floor, video, offsets, steps=60, tv=.006):
    # Fixed orthographic camera. Crop is derived only from initial geometry and action.
    h,w = video.shape[1:3]
    fg = g[:,2]>floor+.015
    v = np.rint(h/2-.5-g[fg,1]/pitch).astype(int)
    u = np.rint(w/2-.5+g[fg,0]/pitch).astype(int)
    dy = np.rint(offsets[:,1]/pitch).astype(int)
    assert np.allclose(dy*pitch,offsets[:,1]) and not offsets[:,0].any()
    y0,y1 = v.min()-dy.max()-5,v.max()-dy.min()+6
    x0,x1 = u.min()-5,u.max()+6
    assert y0>=0 and x0>=0 and y1<=h and x1<=w
    H,W = y1-y0,x1-x0
    idx = torch.tensor((v-y0)*W+u-x0)
    bg = np.median(g[~fg,3:6],axis=0)
    color = torch.tensor(g[fg,3:6]-bg,dtype=torch.float32)
    target = torch.tensor(video[:,y0:y1,x0:x1]-video[0,y0:y1,x0:x1],dtype=torch.float32)
    target = target.permute(0,3,1,2)
    s = g[0,6]/pitch
    t = torch.arange(-3,4)
    kernel = torch.softmax(-t.square()/(2*s*s),0)
    kernel = (kernel[:,None]*kernel[None,:])[None,None]
    # Subtract the moving layer from its original image and add its rigid translation.
    # Valid here for constant revealed background and no crossing of stationary surfaces.
    src = (torch.arange(H)[None,:]+torch.tensor(dy)[:,None])%H
    grid = torch.full((H*W,),-1,dtype=torch.long)
    grid[idx] = torch.arange(len(idx))
    grid = grid.view(H,W)
    pairs = torch.cat([torch.stack((grid[:-1],grid[1:]),-1).reshape(-1,2),
                       torch.stack((grid[:,:-1],grid[:,1:]),-1).reshape(-1,2)])
    a,b = pairs[(pairs>=0).all(1)].T
    logits = torch.zeros(len(idx),requires_grad=True)
    opt = torch.optim.Adam([logits],lr=.24)
    history = []
    for i in range(steps+1):
        p = logits.sigmoid()
        layer = torch.zeros(H*W,3).index_copy(0,idx,p[:,None]*color)
        layer = conv2d(layer.T.reshape(3,1,H,W),kernel,padding=3)[:,0]
        pred = layer[:,src,:].permute(1,0,2,3)-layer
        rgb = (pred-target).square().mean()
        loss = rgb+tv*(p[a]-p[b]).square().mean()
        if i in (0,10,30,steps):
            history.append(float(rgb.detach()))
        if i==steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    prob = np.zeros(len(g))
    prob[fg] = p.detach().numpy()
    return prob,history


def proxies(g,shape,pitch,floor,prob):
    # Harden only after fitting. Median scanline bounds as in entity_b.
    fg = g[:,2]>floor+.015
    v = np.rint(shape[0]/2-.5-g[:,1]/pitch).astype(int)
    u = np.rint(shape[1]/2-.5+g[:,0]/pitch).astype(int)
    ids = np.full(len(g),-1)
    boxes = []
    for chosen in (prob>.5,prob<=.5):
        mask = np.zeros(shape,bool)
        valid = fg & chosen
        mask[v[valid],u[valid]] = True
        labels,n = ndi.label(mask,np.ones((3,3)))
        for k in range(1,n+1):
            region = labels==k
            if region.sum()<12:
                continue
            here = region[v,u]
            ids[here] = len(boxes)
            bounds = []
            for grid in (region,region.T):
                lines = grid[grid.any(1)]
                lo = np.median(lines.argmax(1))-grid.shape[1]/2
                hi = grid.shape[1]/2-np.median(lines[:,::-1].argmax(1))
                bounds.append(((lo+hi)*pitch/2,(hi-lo)*pitch/2))
            (x,a),(y,b) = bounds
            c = (np.median(g[here,2])-floor)/2
            boxes.append([x,-y,floor+c,a,b,c])
    return np.array(boxes).reshape(-1,6),ids
