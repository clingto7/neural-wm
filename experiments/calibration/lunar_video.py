"""Decode real video files; pass only RGB and known actions to identification."""
import argparse
import base64
import json
from pathlib import Path
import subprocess as sp
import sys
import zlib

import numpy as np
from scipy.optimize import minimize

from gravity import rollout, world
from lunar import dynamics, START, TRUTH, DROP, SLIDE, PUSH, IMPACT, TESTS, FRAMES

FPS, W, H = 30, 384, 192
SCALE = np.array([1., .2, 8., 80.])
LOW = np.array([.7,.005,.5,10.])
HIGH = np.array([4.,.6,12.,180.])
CLIPS = dict(drop=DROP, slide=SLIDE, push=PUSH, impact=IMPACT)


class GPU:
    def __init__(self, remote=False):
        cmd = [sys.executable,'-Bu',str(Path(__file__).with_name('lunar_render.py'))]
        if remote:
            cmd = ['ssh','-T','-o','ClearAllForwardings=yes','-o','BatchMode=yes','sentry',
                   'cd ~/ws/neural-wm-runs && CUDA_VISIBLE_DEVICES=0 4c-env/bin/python -Bu '
                   '4c-code/experiments/calibration/lunar_render.py']
        self.proc = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, text=True)

    def call(self, **args):
        print(json.dumps(args,allow_nan=False),file=self.proc.stdin,flush=True)
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError('CUDA renderer exited')
        return json.loads(line)

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=20)


def ff(args, buf=None):
    return sp.run(['ffmpeg','-loglevel','error','-nostdin',*args],input=buf,
                  stdout=sp.PIPE,check=True).stdout


def decode(path):
    raw = ff(['-i',str(path),'-map','0:v:0','-f','rawvideo','-pix_fmt','rgb24','-'])
    if len(raw) != len(FRAMES)*W*H*3:
        raise ValueError('expected 46 frames of 384x192 RGB')
    return raw


def record(gpu, sim, p, action, path):
    q = np.asarray(sim(p,np.asarray(action,float)))
    raw = zlib.decompress(base64.b64decode(gpu.call(render=True,q=q.tolist())['rgb']))
    ff(['-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-',
        '-c:v','libx264rgb','-crf','0','-preset','veryfast',str(path)], raw)
    if decode(path)!=raw:
        raise ValueError('non-lossless RGB round trip')


def fit(gpu, diff, action, path, start, indices, count, budget=18, baseline=None):
    """No oracle model, state, contact time, masks or target parameters in this function."""
    paths = path if isinstance(path,list) else [path]
    raw = b"".join(decode(f) for f in paths)
    gpu.call(video=base64.b64encode(zlib.compress(raw,1)).decode())
    action = np.asarray(action,float)
    actions = np.atleast_2d(action)
    if len(paths) != len(actions) or (len(paths)>1 and count!=len(FRAMES)):
        raise ValueError("multi-clip fits require aligned complete clips")
    idx = np.array(indices)
    scale = SCALE[idx]
    history = []

    def unpack(x):
        p = start.copy()
        p[idx] = x*scale
        return p

    def objective(x):
        values = [diff(unpack(x),a) for a in actions]
        j = np.concatenate([np.asarray(jac)[:count,:,idx] for jac,_ in values]).reshape(-1,len(idx))
        poses = np.concatenate([np.asarray(q[:count]) for _,q in values])
        result = gpu.call(q=poses.tolist())
        gradient = np.asarray(result['grad']).ravel() @ j * scale
        if not np.isfinite(gradient).all():
            raise FloatingPointError('invalid MJX sensitivity')
        history.append((result['loss'], x.copy()))
        return result['loss'], gradient

    original = objective(baseline[idx]/scale)[0] if baseline is not None else None
    x = start[idx]/scale
    loss, grad = objective(x)
    direction = grad/max(np.linalg.norm(grad),1e-12)
    trial = objective(np.clip(x-.0001*direction,LOW[idx]/scale,HIGH[idx]/scale))[0]
    opt = minimize(objective,x,jac=True,method='L-BFGS-B',
                   bounds=list(zip(LOW[idx]/scale,HIGH[idx]/scale)),
                   options=dict(maxiter=budget,maxls=12,ftol=1e-10,gtol=1e-7))
    best, x = min(history,key=lambda item:item[0])
    p = unpack(x)
    row = dict(video="+".join(f.name for f in paths),frames=count,params=p.tolist(),loss=loss if original is None else original,initial=loss,downhill=trial,
               grad=grad.tolist(),best=best,calls=len(history),status=opt.message)
    print(json.dumps(row),flush=True)
    return p,row


def evaluate(p):
    def run(x,a):
        return rollout(world(x[:3],x[3]),a)
    scores = []
    for action in TESTS:
        ref, hit, _ = run(TRUTH,action)
        q, pred, penetration = run(p,action)
        err = (q-ref)[:,[0,1,2,7,8,9]].reshape(-1,2,3)
        scores.append(dict(cm=(100*np.sqrt(np.mean(np.sum(err**2,axis=-1),axis=0))).tolist(),
                           hit=[hit,pred],mm=1000*penetration))
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sentry',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument("--joint",action="store_true")
    parser.add_argument("--cold",action="store_true")
    parser.add_argument('--reuse',action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    sim,diff = dynamics()
    gpu = GPU(args.sentry)
    try:
        if args.cold:
            p,row = fit(gpu,diff,list(CLIPS.values()),[args.out/(n+'.mp4') for n in CLIPS],
                        START,list(range(4)),len(FRAMES),budget=30)
            (args.out/'cold.json').write_text(json.dumps(dict(fit=row,scores=evaluate(p)),indent=2))
            return
        if args.joint:
            results = json.loads((args.out/'results.json').read_text())
            p,row = fit(gpu,diff,list(CLIPS.values()),[args.out/(n+'.mp4') for n in CLIPS],
                        np.array(results['params'][5]),list(range(4)),len(FRAMES),budget=10)
            results['params'] = results['params'][:6]+[p.tolist()]
            results['scores'] = results['scores'][:6]+[evaluate(p)]
            results['joint'] = row
            (args.out/'joint.json').write_text(json.dumps(results,indent=2))
            return
        if not args.reuse:
            for name,action in CLIPS.items():
                record(gpu,sim,TRUTH,action,args.out/(name+'.mp4'))
                print('encoded',name,flush=True)
        log = []
        def update(p,name,idx,count):
            estimate,row = fit(gpu,diff,CLIPS[name],args.out/(name+'.mp4'),p,idx,count)
            log.append(row)
            return estimate
        g = update(START,'drop',[2],16)
        mu = update(g,'slide',[1],16)
        box = update(mu,'push',[0],16)
        impact = update(box,'impact',[3],23)
        full = update(impact,'impact',[3],46)
        frozen = update(START,'slide',[1],16)
        fixed = update(frozen,'push',[0],16)
        stages = np.stack((TRUTH,START,fixed,g,box,full))
        results = dict(params=stages.tolist(),log=log,tests=TESTS,
                       scores=[evaluate(p) for p in stages])
        (args.out/'results.json').write_text(json.dumps(results,indent=2))
    finally:
        gpu.close()


if __name__ == '__main__':
    main()
