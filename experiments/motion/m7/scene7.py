"""M7 v1. Perspective splats, analytic pre-contact motion in two depth planes.
A and B start at rest, known COM impulses along +x/-x. C fixed. 0..15
at 30fps sampled every 3 frames. Local x,z and isotropic radius in m.
"""
import torch as t
import numpy as np
from pathlib import Path
import sys,time

t.set_num_threads(3)
T = t.arange(0,16,3)/30.
Y,X = t.meshgrid(t.arange(20)+.5,t.arange(36)+.5,indexing='ij')
# projection, yaw in rad. World axes x horizontal, y depth, z up.
POS = t.tensor([[-.345,.19,.61],[.345,-.19,.60],[-.65,-.42,-.19]])
LOCAL = t.tensor([[-.048,-.025],[.043,-.021],[0.,.047]])
COL = t.tensor([[[.1,.22,.74],[.15,.59,.78],[.22,.39,.61]],
                [[.81,.26,.13],[.72,.38,.16],[.73,.14,.31]],
                [[.13,.53,.27],[.28,.45,.17],[.12,.39,.37]]])
# B closest, C to the side. Within each thin plane splats use fixed layer
# order. Reference C comes first. Cross-object alpha compositing differentiable.
CASES = ['one','two','one_fixed','two_fixed','two_wrong','two_free','blocked']
# show B, show C, C misregistered, C optimized, extra stripe
MODES = t.tensor([[0,0,0,0,0],[1,0,0,0,0],[0,1,0,0,0],[1,1,0,0,0],
                  [1,1,1,0,0],[1,1,1,1,0],[1,1,0,0,1]],dtype=t.float)
INPUT = (.179,-.172)
FEEDBACK = (.124,-.137)
HELD = (.097,-.112)
# [dx px, gain, mA kg, mB kg, gravity m/s², 9*(x,z,sigma,r,g,b,alpha)]
UNIT = t.tensor([1.,.2,.06,.06,1.]+[.04,.04,.012,.16,.16,.16,.13]*9)
LOW = t.tensor([-2.,.55,.125,.125,7.]+[-.11,-.11,.029,.03,.03,.03,.35]*9)
HIGH = t.tensor([2.,1.3,.36,.36,12.]+[.11,.11,.095,.95,.95,.95,.99]*9)
RATE = UNIT*t.tensor([.13,.15,.09,.09,.085]+[.09,.09,.10,.10,.10,.10,.10]*9)


def worlds(seed,n,case):
    rng = t.Generator().manual_seed(seed)
    def u(*shape):
        return t.rand(n,*shape,generator=rng)
    def signed(*shape):
        return (u(*shape)-.5).sign()*(.35+.6*u(*shape))
    modes = MODES[t.as_tensor(case).long().expand(n)]
    yaw = (u()-.5)*.24
    p = t.zeros(n,68)
    p[:,:5] = t.tensor([0.,1.,.22,.22,9.81])
    p[:,2:4] += (u(2)-.5)*.044
    splat = p[:,5:].view(n,3,3,7)
    splat[:,:,:,:2] = LOCAL+.012*(u(3,3,2)-.5)
    splat[:,:,:,2] = .057+.009*(u(3,3)-.5)
    splat[:,:,:,3:6] = COL+.07*(u(3,3,3)-.5)
    splat[:,:,:,6] = .84
    target = p.clone()
    target[:,:5] += signed(5)*UNIT[:5]*(u(5)<t.tensor([.86,.75,.70,.70,.75]))
    v = target[:,5:].view(n,3,3,7)
    v[:,:2,:,:2] += (.030*signed(2,1,2)+.012*signed(2,3,2))*(u(2,1,1)<.70)
    v[:,:2,:,2:] += UNIT[7:12]*signed(2,3,5)*(u(2,1,1)<.7)
    # Error in estimated C, independent of camera displacement.
    splat[:,2,:,0] += .052*signed(1)*modes[:,2:3]
    target = target.clamp(LOW,HIGH)
    stripe = t.stack([13+10*u(),(u()-.5)*16,.16+.49*u()],1)
    return p,target,yaw,modes,stripe


def centers(p,action):
    x = POS[None,:2,0,None]+t.tensor(action)[None,:,None]*T/p[:,2:4,None]
    z = POS[None,:2,2,None]-.5*p[:,4,None,None]*T**2
    return x,z


def image(p,yaw,modes,action=INPUT):
    n = len(p)
    g = p[:,5:].reshape(n,3,3,7)
    x,z = centers(p,action)
    x = t.cat([x,POS[2,0].expand(n,1,len(T))],1)
    z = t.cat([z,POS[2,2].expand(n,1,len(T))],1)
    x = x[:,:,None]+g[:,:,:,0,None]
    z = z[:,:,None]+g[:,:,:,1,None]
    c,s = yaw.cos()[:,None,None,None],yaw.sin()[:,None,None,None]
    y = POS[None,:,None,1,None]
    f = 41./(3.+y*c-x*s)
    u = 18+p[:,0,None,None,None]+f*(c*x+s*y)
    v = 10-f*z
    var = (f*g[:,:,:,2,None]).square()+.16
    def grid(a):
        return a.reshape(n,9,len(T),1,1)
    a = (-.5*((X-grid(u)).square()+(Y-grid(v)).square())/grid(var)).exp()
    vis = t.cat([t.ones(n,1),modes[:,:2]],1)
    a = a*grid((g[:,:,:,6]*vis[:,:,None])[:,:,:,None].expand(-1,-1,-1,len(T)))
    color = g[:,:,:,3:6].reshape(n,9,3)
    # Back to front over known uniform background.
    img = .74
    for i in range(9):
        img = img+a[:,i,...,None]*(color[:,i,None,None,None,:]-img)
    return img*p[:,1,None,None,None,None]


def observe(target,yaw,modes,stripe):
    obs = image(target,yaw,modes)
    mid = stripe[:,0,None]+stripe[:,1,None]*(T-.25)
    mask = ((X-mid[:,:,None,None]).abs()<1.8)&(modes[:,4,None,None,None]>0)
    return t.where(mask[...,None],stripe[:,2,None,None,None,None],obs)


def score(p,y,yaw,modes):
    # Nuisance parameters reset for the new camera. Metric on A available in all cases.
    x,z = centers(p,HELD)
    u,v = centers(y,HELD)
    cm = 100*((x-u).square()+(z-v).square()).mean(2).sqrt()
    def replay(w):
        a = w.clone()
        a[:,:2] = t.tensor([0.,1.])
        return image(a,yaw+.43,modes,HELD)
    rgb = 255*(replay(p)-replay(y)).square().mean((1,2,3,4)).sqrt()
    diff = (p-y).abs()
    ga = diff[:,5:26].reshape(-1,3,7)
    return t.stack([cm[:,0],cm[:,1],rgb,diff[:,0],diff[:,2]*1000,diff[:,4],
                    ga[:,:,:2].mean((1,2))*1000,ga[:,:,3:6].mean((1,2)),ga[:,:,6].mean(1)],1)
