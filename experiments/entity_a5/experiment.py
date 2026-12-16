"""A5-v1. Read sensors only until after all models have been frozen.
Hold out open clips 5..9 and solid 2..3. Two cameras, 144x176, 40 Hz.
Score frames 7..24 in full, including invisible probe periods. SI units.
"""
from pathlib import Path
import sys,json
import numpy as np
import torch
from model import reconstruct,proxy,query,draw,cost,trajectory,FRAMES,R,infer,loss

DEFAULT=.65

def calibrate(root,cloud,views,train):
    base=proxy(cloud,np.load(root/'0/release.npy'))
    c=base['center']
    rad,top,table=base['radius'],base['cap'],base['table']
    heights=np.arange(table-.008,top+.009,.002)
    samples=[]
    direct=[]
    for i in train:
        folder=root/str(i)
        b=np.load(folder/'release.npy')
        d=np.linalg.norm(b[:2]-c)
        clip=np.load(folder/'clip.npy')
        lut=cost(views,b,clip).sum(0)
        err,h,e=infer([(lut,b[2])],heights)
        direct.append(query(cloud,b[:2],table))
        samples.append((float(d),h,e,err,lut,float(b[2])))
    # Candidate support patches in the measured workspace: elevated top, inner
    # depression and surrounding table. Infer radial extent from probe evidence.
    interior=[s for s in samples if s[0]<rad-R]
    exterior=[s for s in samples if s[0]>rad+R]
    lip=[s for s in samples if abs(s[0]-rad)<=R]
    def fit(subset,hs):
        return infer([(s[4],s[5]) for s in subset],hs)
    def direct_bounce(inside):
        # Same coefficient shared across all calibration drops in this region.
        subset=[(s,h) for s,h in zip(samples,direct) if
                (s[0]<rad-R if inside else s[0]>rad+R)]
        if not subset:
            return DEFAULT
        def objective(e):
            return sum(loss(torch.tensor(s[4]),s[5],torch.tensor(h,dtype=torch.float64),e)
                       for s,h in subset)/len(subset)
        choices=torch.linspace(.22,.96,75,dtype=torch.float64)
        candidate=choices[objective(choices).argmin()].clone().requires_grad_()
        opt=torch.optim.Adam([candidate],lr=.0012)
        best=None
        for _ in range(36):
            err=objective(candidate)
            rec=(err.item(),candidate.item())
            if best is None or rec<best:
                best=rec
            opt.zero_grad()
            err.backward()
            opt.step()
        return best[1]
    _,h,e=fit(interior,heights)
    _,_,solid_e=fit(interior,[top])
    lower=h<top-R
    extent=0.
    if lower:
        outer=min([s[0] for s in lip if s[1]>h+R]+[rad])
        extent=.5*(max(s[0] for s in interior)+outer)
    table_fit=fit(exterior,heights)[1:] if exterior else (table,DEFAULT)
    return dict(**base,samples=[s[:4] for s in samples],height=h,bounce=e,solid_e=solid_e,
                extent=extent,depth_e=[direct_bounce(True),direct_bounce(False)],table_fit=table_fit,hollow=bool(lower))

def predict(base,g,b,mode):
    d=np.linalg.norm(b[:2]-base['center'])
    cap=base['cap']
    h=base['table'] if d>base['radius']+R else cap
    e=DEFAULT
    if mode in ('depth','depth_fit'):
        h=query(g,b[:2],h)
    if mode=='depth_fit':
        if d<base['radius']-R:
            e=base['depth_e'][0]
        if d>base['radius']+R:
            e=base['depth_e'][1]
    if mode=='response' and d<base['radius']-R:
        e=base['solid_e']
    if mode in ('shape','joint'):
        if d>base['radius']+R:
            h,e=base['table_fit']
        elif d<base['extent'] or (not base['hollow'] and d<base['radius']-R):
            h,e=base['height'],base['bounce']
        if mode=='shape':
            e=DEFAULT
    z=trajectory(float(b[2]),torch.tensor(h,dtype=torch.float64),torch.tensor(e,dtype=torch.float64)).numpy()
    xyz=np.tile(b,(len(z),1))
    xyz[:,2]=z
    return xyz

def evaluate(root,g,views,base,test):
    rows={}
    for i in test:
        folder=root/str(i)
        b=np.load(folder/'release.npy')
        clips=np.load(folder/'clip.npy')[:,1:]
        outputs={'reference':clips}
        methods={}
        for mode in ('solid','response','depth','depth_fit','shape','joint'):
            xyz=predict(base,g,b,mode)
            prediction=[]
            for view in views:
                delta,_,_=draw(view,b,xyz[:,2])
                prediction.append(np.uint8(np.round(255*(view[-1]+delta).clip(0,1))))
            outputs[mode]=np.stack(prediction)
            outputs[mode+'_xyz']=xyz
        # Hidden data available only to the evaluator.
        truth=np.load(folder/'oracle.npy')[FRAMES]
        outputs['ref_xyz']=truth
        for mode in ('solid','response','depth','depth_fit','shape','joint'):
            err=outputs[mode].astype(float)-clips
            delta=outputs[mode+'_xyz']-truth
            target=clips.astype(float)-np.array([v[-1] for v in views])[:,None]*255
            methods[mode]=dict(rgb_rmse=float(np.sqrt((err**2).mean())),
                relative=float((err**2).sum()/(target**2).sum()),
                per_view=np.sqrt((err**2).mean((1,2,3,4))).tolist(),
                cm=float(100*np.sqrt(np.mean(np.sum(delta**2,axis=1)))),
                speed=float(np.sqrt(np.mean(np.sum((40*np.diff(delta,axis=0))**2,axis=1)))))
        rows[i]=methods
        np.savez_compressed(folder/'comparison.npz',**outputs)
    return rows

if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    for name,train,test in [('open',range(5),range(5,10)),('solid',range(2),range(2,4))]:
        folder=root/name
        g,views=reconstruct(folder)
        np.savez_compressed(folder/'splats.npz',xyzrgb=g,sigma=.62*views[0][1])
        base=calibrate(folder,g,views,train)
        print(name,base,flush=True)
        (folder/'model.json').write_text(json.dumps(base,indent=2))
        rows=evaluate(folder,g,views,base,test)
        (folder/'scores.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
        for i,row in rows.items():
            print(i,[(m,round(q['rgb_rmse'],2),round(q['cm'],2)) for m,q in row.items()])
