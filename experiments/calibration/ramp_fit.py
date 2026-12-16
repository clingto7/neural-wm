"""Fit Blender's tilted-plate clip with MJX and nvdiffrast."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np
from lunar_video import GPU, decode, fit, record, ff
from lunar import FRAMES

CASES = dict(train=(15.,1.25), reverse=(-15.,1.25), lower=(15.,.90), steep=(25.,1.50))


def dynamics():
    xml = """<mujoco>
    <option timestep="0.0010416666666666667" iterations="8"/>
    <worldbody>
      <geom name="plate" pos=".75 0 .15" type="box" size=".2 .15 .05"/>
      <body><freejoint/><geom name="ball" type="sphere" size=".08" mass=".8"/></body>
    </worldbody>
    <contact><pair geom1="plate" geom2="ball" solref="-40000 -110" condim="1"/></contact>
    </mujoco>"""
    base = mjx.put_model(mujoco.MjModel.from_xml_string(xml))
    initial = mjx.make_data(base)

    def simulate(params, action):
        angle, height = action
        a = jnp.deg2rad(angle)/2
        rot = jnp.array([jnp.cos(a),0.,jnp.sin(a),0.])
        model = base.replace(geom_quat=base.geom_quat.at[0].set(rot),
                             opt=base.opt.replace(gravity=base.opt.gravity.at[2].set(-params[2])),
                             pair_solref=base.pair_solref.at[0,1].set(-params[3]))
        d = initial.replace(qpos=initial.qpos.at[:3].set(jnp.array([.75,0.,height])))

        def step(state,_):
            s = mjx.step(model,state)
            return s, s.qpos

        _,q = jax.lax.scan(step,d,None,length=1440)
        ball = jnp.vstack((d.qpos,q))[FRAMES*4]
        plate = jnp.concatenate((base.geom_pos[0],rot))
        return jnp.concatenate((jnp.broadcast_to(plate,ball.shape),ball),axis=1)

    def aux(p,a):
        q = simulate(p,a)
        return q,q
    return jax.jit(simulate),jax.jit(jax.jacfwd(aux,has_aux=True))


class MotionGPU(GPU):
    use_motion = True

    def call(self, **args):
        return super().call(motion=self.use_motion, **args)


def main(out,remote,motion,hybrid,gravity):
    sim,diff = dynamics()
    gpu = MotionGPU(remote) if motion or hybrid else GPU(remote)
    try:
        # Only the last two entries are active. Same four-slot interface as lunar_video.
        initial = np.array([.8,0.,9.81,110.])
        p = initial.copy()
        log = []
        for idx,count in ((2,16),(3,26),(3,46)):
            if idx == 2 and gravity is not None:
                p[2] = gravity
                log.append(dict(frozen_gravity=gravity))
                continue
            if hybrid:
                gpu.use_motion = idx == 3
            p,row = fit(gpu,diff,CASES['train'],out/'train.mp4',p,[idx],count)
            log.append(row)
        scores = {}
        # Open evaluation-only traces after freezing the estimate.
        for name,action in CASES.items():
            ref = np.array(json.loads((out/(name+'.json')).read_text()))
            video = out/(name+'.mp4')
            rgb = np.frombuffer(decode(video),dtype=np.uint8).astype(float)/255
            scores[name] = []
            movies = [video]
            for label,x in [('before',initial),('after',p)]:
                pred = np.asarray(sim(x,np.array(action)))[:,7:10]
                path = out/(name+'-'+label+'.mp4')
                record(gpu,sim,x,action,path)
                movies.append(path)
                px = np.frombuffer(decode(path),dtype=np.uint8).astype(float)/255
                scores[name].append(dict(cm=100*np.sqrt(np.mean(np.sum((ref-pred)**2,axis=1))),
                                         mse=np.mean((rgb-px)**2),end=pred[-1].tolist()))
            print(name,scores[name],flush=True)
            ff(['-y',*[k for f in movies for k in ('-i',str(f))],'-filter_complex',
                'hstack=inputs=3,setpts=2*PTS','-c:v','libx264','-pix_fmt','yuv420p',
                '-crf','12','-movflags','+faststart',str(out/(name+'-compare.mp4'))])
        (out/'results.json').write_text(json.dumps(dict(log=log,scores=scores),indent=2))
    finally:
        gpu.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--sentry',action='store_true')
    parser.add_argument('--motion',action='store_true')
    parser.add_argument('--hybrid',action='store_true')
    parser.add_argument('--gravity',type=float,help='Reuse a previous RGB fit')
    args = parser.parse_args()
    main(args.out,args.sentry,args.motion,args.hybrid,args.gravity)
