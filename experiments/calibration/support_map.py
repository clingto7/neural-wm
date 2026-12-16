"""Orthographic RGB-D to Gaussian support samples and incremental box proxies."""
import sys,json,subprocess
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,binary_closing,label,binary_fill_holes
import mujoco

H,W = 220,380
pixel = .005
v,u = np.mgrid[:H,:W]
X,Y = (u+.5-W/2)*pixel,(H/2-v-.5)*pixel


def plane(z):
    # Horizontal dominant layer is a prior. Depth and extent are inferred.
    bins = np.arange(0.,3.01,.01)
    center = bins[np.argmax(np.histogram(z,bins)[0])]+.005
    mask = abs(z-center)<.015
    A = np.stack([X,Y,np.ones_like(X)],2)
    beta = np.linalg.lstsq(A[mask],z[mask],rcond=None)[0]
    return A@beta


def rectangles(mask):
    # Greedy exact cover of occupied cells into axis-aligned boxes.
    left = mask.copy()
    while left.any():
        i,j = np.argwhere(left)[0]
        b = j
        while b<W and left[i,b]:
            b += 1
        k = i+1
        while k<H and left[k,j:b].all():
            k += 1
        left[i:k,j:b] = False
        yield ((j+b-W)*pixel/2,(H-i-k)*pixel/2,(b-j)*pixel/2,(k-i)*pixel/2)


def learn(out,noise=0,seed=10):
    rng = np.random.default_rng(seed)
    seen = np.zeros((H,W),bool)
    free = seen.copy()
    color = np.zeros((H,W,3))
    maps = []
    for i in range(4):
        z = np.load(out/f'z{i}.npy')+rng.normal(0,noise,(H,W))
        if noise:
            z[rng.random(z.shape)<.05] = np.nan
        if not i:
            plane_z = plane(z)
        rgb = np.frombuffer(subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(out/f'rgb{i}.png'),
            '-f','rawvideo','-pix_fmt','rgb24','-']),np.uint8).reshape(H,W,3)/255.
        valid = abs(z-plane_z)<.009
        free |= z>plane_z+.018
        fresh = valid & ~seen
        seen |= valid
        color[fresh] = rgb[fresh]
        # Fit fixed-scale tangent Gaussian colors on measured samples, retain previous anchors.
        weight = gaussian_filter(seen.astype(float),.8)
        for _ in range(4):
            pred = gaussian_filter(color,(.8,.8,0))/np.maximum(weight[...,None],1e-8)
            color[valid] = np.clip(color[valid]+.55*(rgb[valid]-pred[valid]),0,1)
        support = (weight>.55)&~free
        c,n = label(support)
        support = c==(np.argmax(np.bincount(c.ravel())[1:])+1)
        height = float(2.4-np.median(plane_z[seen]))
        maps.append((support,height))
        if not noise:
            np.savez(out/f'map{i}.npz',xyz=np.column_stack([X[seen],Y[seen],2.4-plane_z[seen]]),
                rgb=color[seen],sigma_m=.8*pixel,weight=weight,free=free,support=support,
                new=int(fresh.sum()),height=height)
    return maps


def rollout(boxes,height,bodies):
    solids = ''.join(f'<geom type="box" pos="{x} {y} {height-.015}" size="{a} {b} .015"/>' for x,y,a,b in boxes)
    balls = ''.join(f'<body pos="{x} {y} {z}"><freejoint/><geom type="sphere" size="{r}" mass=".08"/></body>'
                    for x,y,z,r,speed in bodies)
    model = mujoco.MjModel.from_xml_string(f'<mujoco><option timestep="0.001" iterations="12"/>'
        '<default><geom friction=".1 .001 .001" solref=".006 .55"/></default>'
        f'<worldbody>{solids}{balls}</worldbody></mujoco>')
    data = mujoco.MjData(model)
    data.qvel[::6] = [b[-1] for b in bodies]
    states,contacts = [],[]
    for k in range(501):
        states.append(data.qpos.reshape(-1,7)[:,:3].copy())
        mujoco.mj_step(model,data)
        for contact in data.contact:
            a,b = sorted(model.geom_bodyid[contact.geom])
            if a>0:
                contacts.append(k)
    return np.array(states),contacts


def evaluate(maps,out=None):
    # Evaluation-only fixed actions. No locations or labels enter mapping.
    sites = [(.22,-.1),(.46,.20),(-.49,-.13),(-.20,-.26)]
    bodies = [(x,y,.98,.025,0) for x,y in sites]
    pair = [(.075,-.10,.7505,.03,.62),(.22,-.1,.7505,.03,0.)]
    rows = {}
    controls = [('fill',binary_fill_holes(maps[0][0]),maps[0][1])]
    for name,mask,h in [(str(i),m,z) for i,(m,z) in enumerate(maps)]+controls:
        boxes = list(rectangles(mask))
        q,_ = rollout(boxes,h,bodies)
        p,contacts = rollout(boxes,h,pair)
        rows[name] = dict(boxes=len(boxes),height=h,supported=(q[-1,:,2]>.69).tolist(),
                          impact_ms=contacts[0] if contacts else None,second_dx_cm=float((p[-1,1,0]-.22)*100))
        if out:
            np.savez(out/f'test-{name}.npz',drops=q,pair=p,mask=mask)
    return rows


if __name__=='__main__':
    out = Path(sys.argv[1])
    clean = evaluate(learn(out),out)
    noisy = [evaluate(learn(out,.002,seed)) for seed in range(3)]
    (out/'support.json').write_text(json.dumps(dict(clean=clean,noisy=noisy),indent=2))
    print(clean)
    print([x['3'] for x in noisy])
