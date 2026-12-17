"""Frozen 5D candidate selection. No test actions or reference state inputs."""
from pathlib import Path
import itertools
import json
import subprocess
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'motion'))
from motion import camera, TARGET, W, H, N, SHOTS, features, observe, dynamics, j

NAMES = ['damping','friction','gravity','stiffness','mass']
TAGS = 'PSJK'


def read(path):
    raw = subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(path),
                                   '-pix_fmt','rgb24','-f','rawvideo','-'])
    return np.frombuffer(raw,np.uint8).reshape(N,H,W,3)/255.


def center(film):
    # Diagnostic for a fixed camera with one moving body. No spatial mask or shape fit.
    weight = ((film-np.median(film,axis=0))**2).sum(-1)
    def median(marginal):
        cdf = marginal.cumsum(1)
        return (cdf<.5*cdf[:,-1:]).sum(1)+.5
    assert np.all(weight.sum((1,2))>0)
    return np.stack([median(weight.sum(1)),median(weight.sum(2))],1)


def project(xyz,eye):
    v,k = camera(eye,TARGET,W,H)
    uvz = (xyz@v[:3,:3].T+v[:3,3])@k.T
    assert np.all(uvz[...,2]>0)
    return uvz[...,:2]/uvz[...,2:]


def observed(archive,shot):
    ref = read(archive/f'spin/{shot}.mp4')
    target = features(j.asarray(observe(ref,'clean')))
    metrics = {}
    for key in TAGS:
        clip = read(archive/f'wide/{shot}-{key}.mp4')
        z = features(j.asarray(observe(clip,'clean')))
        metrics[key] = dict(mae=float(abs(clip-ref).mean()*255),
                            mse=float(((clip-ref)**2).mean()),
                            motion=float(((z-target)**2).sum((-1,-2)).mean()))
    return metrics,center(ref)


def subset_bank(params):
    # Initial velocity is prescribed. No mass update in the subset test.
    start,end = [np.asarray(params[key]) for key in 'JK']
    return {''.join(map(str,bits)):np.where([*bits,0],end,start)
            for bits in itertools.product((0,1),repeat=4)}


def sensitivity(p,shot,diff):
    h,v,eye = SHOTS[shot]
    jac,q = map(np.asarray,diff(j.asarray(p),h,v))
    view,k = camera(eye,TARGET,W,H)
    uvz = (q[:,:3]@view[:3,:3].T+view[:3,3])@k.T
    du = (k@view[:3,:3])@jac[:,:3,:]
    u = uvz[:,:,None]
    ray = (du[:,:2]-u[:,:2]*du[:,2:]/u[:,2:])/u[:,2:]
    return ray*(.1*np.asarray(p))


def select(archive,out):
    params = json.loads((archive/'wide/fit.json').read_text())['params']
    assert params['S']==params['P']
    bank = subset_bank(params)
    sim,diff = dynamics()
    report = dict(archive=params,subset={k:v.tolist() for k,v in bank.items()},order=NAMES)
    tracks = {}
    rays = []
    for label,shot in [('A','train'),('B','slow')]:
        h,v,eye = SHOTS[shot]
        metrics,t = observed(archive,shot)
        tracks[label] = t.tolist()
        ray = sensitivity(params['J'],shot,diff)
        rays.append(ray)
        rows = {}
        for tag,p in {**params,**bank}.items():
            q = np.asarray(sim(j.asarray(p),h,v))
            err = project(q[:,:3],eye)-t
            rms = float(np.sqrt(np.mean((err**2).sum(1))))
            if tag in TAGS:
                metrics[tag]['center_px'] = rms
            else:
                rows[tag] = rms
        picks = {k:min(TAGS,key=lambda x:metrics[x][k]) for k in metrics['P']}
        report[label] = dict(shot=shot,metrics=metrics,selected=picks,subset_px=rows,
                             subset_pick=min(rows,key=rows.get))
        print(label,picks,report[label]['subset_pick'],flush=True)
    signals = {}
    for key,r in [('A7',rays[0][:7]),('A',rays[0]),('B',rays[1]),('AB',np.concatenate(rays))]:
        a = r.reshape(-1,5)/np.sqrt(len(r))
        norm = np.linalg.norm(a,axis=0)
        # Unique component against the span of all other visible directions.
        unique = []
        for i in range(5):
            others = a[:,(norm>1.e-9)&(np.arange(5)!=i)]
            resid = a[:,i]-others@np.linalg.lstsq(others,a[:,i],rcond=None)[0]
            unique.append(float(np.linalg.norm(resid)))
        signals[key] = dict(rms_px=norm.tolist(),unique_px=unique)
    report.update(tracks=tracks,sensitivity=signals)
    (out/'choices.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    select(*map(Path,sys.argv[1:]))
