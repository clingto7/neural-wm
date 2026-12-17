"""6A. Direct, staged optimization of physics and RGB, with known membership."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
import torch
from dynamics import DEFAULT, START, solver
from render import Scene


def positions(scene, ids, pose):
    local = scene.x[ids]-torch.tensor(START)
    r = torch.nn.functional.normalize(pose[3:],dim=0)
    imag = r[1:].expand_as(local)
    t = 2*torch.linalg.cross(imag,local)
    x = scene.x.clone()
    x[ids] = local+r[0]*t+torch.linalg.cross(imag,t)+pose[:3]
    return x


def calibrate(data, out):
    out.mkdir()
    folder = data/'impulse'
    action = json.loads((folder/'action.json').read_text())
    scene = Scene(folder/'multi.npz',folder/'view0.npz',pitch=.025,down=2)
    # Explicitly privileged calibration control. Only initial labels are read.
    with np.load(folder/'truth-multi.npz') as f:
        ids = torch.from_numpy(f['labels'][scene.keep]>0)
    run = solver()
    scale = np.array([.10,2.])
    history = []

    def objective(delta):
        p = DEFAULT+delta*scale
        q,j = run(p,action)
        pose = torch.tensor(q,requires_grad=True)
        loss = 0.
        for frame in range(1,14):
            x = positions(scene,ids,pose[frame])
            value = scene.residual(x,frame).square().sum()/13
            value.backward()
            loss += float(value.detach())
        g = np.einsum('ijk,ij->k',j,pose.grad.numpy())
        history.append([*p,loss,*g])
        print('physics',len(history), np.round(history[-1],6),flush=True)
        return loss,g*scale

    result = minimize(objective,np.zeros(2),jac=True,method='L-BFGS-B',
                      bounds=[(-1.7,1.5),(-1.5,1.5)],options={'maxiter':18,'maxls':8})
    # Hard sorting can interrupt a line search. Keep lowest training loss.
    p = np.array(min(history,key=lambda r:r[2])[:2])
    q,_ = run(p,action)
    rgb = torch.logit(scene.color,eps=1e-4).requires_grad_()
    opt = torch.optim.Adam([rgb],lr=.055)
    steps = []
    for step in range(13):
        opt.zero_grad()
        loss = 0.
        for frame in (0,2,4,6,8,10,12,13):
            x = positions(scene,ids,torch.tensor(q[frame]))
            value = (scene.render(x,rgb.sigmoid())-scene.ref[frame]).square().mean()/8
            value.backward()
            loss += float(value.detach())
        steps.append([loss,float(rgb.grad.norm())])
        if step < 12:
            opt.step()
    np.savez(out/'world.npz',params=p,keep=scene.keep,member=ids.numpy(),
             rgb=rgb.detach().sigmoid().numpy())
    info = dict(physics=history,optimizer=str(result.message),params=p.tolist(),color=steps)
    (out/'train.json').write_text(json.dumps(info,indent=2,allow_nan=False))
    print('frozen',p,steps[0],steps[-1],flush=True)

    # No observation from these actions enters calibration.
    for name in ('impulse','velocity','reverse'):
        act = json.loads((data/name/'action.json').read_text())
        np.savez(out/f'{name}.npz',initial=run(DEFAULT,act)[0],fitted=run(p,act)[0])

if __name__ == '__main__':
    calibrate(*map(Path,sys.argv[1:]))
