"""Fit only ball/table contact damping from one Blender RGB clip."""
import argparse
import base64
import json
from pathlib import Path
import subprocess as sp
import zlib

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np
from scipy.optimize import minimize

from room_cases import W,H,N,FPS,CASES
from lunar_video import GPU, ff

WORKER = ('cd ~/ws/interactive-gs && export CUDA_HOME=/usr CC=/usr/bin/gcc-12 '
          'CXX=/usr/bin/g++-12 MAX_JOBS=3 TORCH_CUDA_ARCH_LIST=8.9 CUDA_VISIBLE_DEVICES=0; '
          '../.venvs/interactive-gs/bin/python -Bu ../neural-wm-runs/4c-code/experiments/calibration/room_worker.py')


def dynamics():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><option timestep="0.0010416666666666667" iterations="8"/>
    <worldbody>
      <geom name="table" type="box" pos="0 0 .685" size=".825 .475 .035"/>
      <body pos=".22 -.1 .8065"><freejoint/><geom name="ball" type="sphere" size=".0865" mass=".18"/></body>
    </worldbody>
    <contact><pair geom1="table" geom2="ball" solref="-40000 -110" condim="1"/></contact></mujoco>
    """)
    base = mjx.put_model(model)
    initial = mjx.make_data(base)

    def simulate(b,gap):
        m = base.replace(pair_solref=base.pair_solref.at[0,1].set(-b))
        d = initial.replace(qpos=initial.qpos.at[2].add(gap))
        def step(state,_):
            s = mjx.step(m,state)
            return s,s.qpos[:3]
        _,pos = jax.lax.scan(step,d,None,length=(N-1)*(960//FPS))
        return jnp.vstack((d.qpos[:3],pos))[::960//FPS]

    def aux(b,gap):
        q = simulate(b,gap)
        return q,q
    return jax.jit(simulate),jax.jit(jax.jacfwd(aux,has_aux=True))


class RoomGPU(GPU):
    def __init__(self, worker=WORKER):
        self.proc = sp.Popen(['ssh','-T','-o','ClearAllForwardings=yes','-o','BatchMode=yes',
                              'sentry',worker],stdin=sp.PIPE,stdout=sp.PIPE,text=True)
        print('loaded',self.proc.stdout.readline(),flush=True)


def decode(path):
    raw = ff(['-i',str(path),'-f','rawvideo','-pix_fmt','rgb24','-'])
    assert len(raw) == W*H*N*3
    return raw


def fit(gpu,diff,path):
    raw = decode(path)
    gpu.call(target=base64.b64encode(zlib.compress(raw,1)).decode())
    b = 110.
    log = []
    for count in (15,23,N):
        history = []
        def evaluate(x):
            p = 80.*x[0]
            j,q = map(np.asarray,diff(p,CASES['train'][0]))
            r = gpu.call(case='train',centers=q[:count].tolist())
            grad = np.sum(j[:count]*np.asarray(r['grad']))
            if not np.isfinite(grad):
                raise ValueError('invalid gradient')
            history.append((r['loss'],p,grad))
            return r['loss'],np.array([grad*80.])
        result = minimize(evaluate,[b/80.],jac=True,method='L-BFGS-B',bounds=[(.0625,2.25)],
                          options=dict(maxiter=14,maxls=10,ftol=1e-8,gtol=1e-6))
        best = min(history,key=lambda item:item[0])
        b = best[1]
        row = dict(frames=count,start=history[0],best=best,calls=len(history),status=result.message)
        print(row,flush=True)
        log.append(row)
    return b,log


def score(gpu,sim,out,b):
    scores = {}
    for case,(gap,_) in CASES.items():
        ref = np.asarray(json.loads((out/(case+'.json')).read_text()))
        movie = out/(case+'.mp4')
        def array(raw):
            return np.frombuffer(raw,np.uint8).reshape(N,H,W,3).astype(np.float32)/255
        target = array(decode(movie))
        paths = [movie]
        scores[case] = {}
        for label,p in [('before',110.),('after',b),('reference_pose',None)]:
            q = ref if p is None else np.asarray(sim(p,gap))
            r = gpu.call(case=case,centers=q.tolist(),render=True)
            buf = zlib.decompress(base64.b64decode(r['rgb']))
            pred = array(buf)
            delta = target-pred
            temporal = delta-delta[:1]
            paths.append(out/(case+'-'+label+'.mp4'))
            ff(['-y','-f','rawvideo','-s',f'{W}x{H}','-pix_fmt','rgb24','-r',str(FPS),'-i','-',
                '-c:v','libx264rgb','-crf','0',str(paths[-1])],buf)
            scores[case][label] = dict(cm=float(100*np.sqrt(np.mean(np.sum((ref-q)**2,axis=1)))),
                mse=float(np.mean(delta**2)),motion=float(np.mean(temporal**2)),render_s=r['seconds'])
        ff(['-y',*[s for f in paths[:3] for s in ('-i',str(f))],'-filter_complex',
            'hstack=inputs=3,setpts=3*PTS','-c:v','libx264','-pix_fmt','yuv420p','-crf','13',
            '-movflags','+faststart',str(out/(case+'-compare.mp4'))])
        print(case,scores[case],flush=True)
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    sim,diff = dynamics()
    gpu = RoomGPU()
    try:
        b,log = fit(gpu,diff,args.out/'train.mp4')
        scores = score(gpu,sim,args.out,b)
        (args.out/'results.json').write_text(json.dumps(dict(b=b,log=log,scores=scores),indent=2))
    finally:
        gpu.close()
