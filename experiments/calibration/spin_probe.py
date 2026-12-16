"""5C. RGB-only calibration with a free rigid ball and bounded contact parameters."""
import argparse, base64, json, zlib
from pathlib import Path
import numpy as np
from room_probe import jax,jnp,mujoco,mjx,RoomGPU,WORKER,decode,ff
from room_cases import N,FPS,H,W
from spin_cases import SHOTS


def dynamics():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><option timestep="0.0010416666666666667" iterations="8" cone="elliptic"/>
    <worldbody>
      <geom name="table" type="box" pos="0 0 .685" size=".825 .475 .035"/>
      <body pos=".11 -.1 .8065"><freejoint/><geom name="ball" type="sphere" size=".0865" mass=".18"/></body>
    </worldbody>
    <contact><pair geom1="table" geom2="ball" solref="-40000 -110" condim="3"/></contact></mujoco>
    """)
    base = mjx.put_model(model)
    initial = mjx.make_data(base)

    def simulate(params,gap,v):
        b,mu = params[:2]
        m = base.replace(pair_solref=base.pair_solref.at[0,1].set(-b),
                         pair_friction=base.pair_friction.at[0,:2].set(mu))
        if len(params)==5:
            gravity,stiffness,mass = params[2:]
            scale = mass/.18
            m = m.replace(opt=m.opt.replace(gravity=m.opt.gravity.at[2].set(-gravity)),
                          pair_solref=m.pair_solref.at[0,0].set(-stiffness),
                          body_mass=m.body_mass*scale,body_inertia=m.body_inertia*scale,
                          body_subtreemass=m.body_subtreemass*scale,body_invweight0=m.body_invweight0/scale,
                          dof_invweight0=m.dof_invweight0/scale,dof_M0=m.dof_M0*scale)
        d = initial.replace(qpos=initial.qpos.at[2].add(gap),qvel=initial.qvel.at[0].set(v))
        def step(state,_):
            s = mjx.step(m,state)
            return s,s.qpos
        _,pos = jax.lax.scan(step,d,None,length=(N-1)*(960//FPS))
        return jnp.vstack((d.qpos,pos))[::960//FPS]

    def aux(params,gap,v):
        q = simulate(params,gap,v)
        return q,q
    return jax.jit(simulate),jax.jit(jax.jacfwd(aux,has_aux=True))


def run(out):
    sim,diff = dynamics()
    gpu = RoomGPU(WORKER.replace('room_worker','spin_worker'))
    initial = [110.,.006]
    params = {'initial':initial}
    logs = {}
    try:
        raw = decode(out/'train.mp4')
        gpu.call(target=base64.b64encode(zlib.compress(raw,1)).decode())
        for mode in 'ABCD':
            gpu.call(mode=mode,reset=True)
            p = np.array(params['A'] if mode=='C' else initial)
            log = logs[mode] = []
            for n,steps,lr in [(15,22,8.),(23,12,2.),(31,12,.6)]:
                m,v = np.zeros(2),np.zeros(2)
                for k in range(1,steps+1):
                    j,q = map(np.asarray,diff(jnp.array(p),*SHOTS['train'][:2]))
                    r = gpu.call(mode=mode,case='train',edit=mode!='A',poses=q[:n].tolist())
                    grad = np.einsum('ijk,ij->k',j[:n],np.asarray(r['grad']))
                    log.append([n,*p,r['loss'],*grad,r['appearance_grad']])
                    if not np.isfinite(log[-1]).all():
                        raise ValueError(log[-1])
                    if mode in 'AD':
                        m = .8*m+.2*grad
                        v = .95*v+.05*grad**2
                        step = (m/(1-.8**k))/(np.sqrt(v/(1-.95**k))+1e-10)
                        p = np.clip(p-lr*np.array([1.,.00024])*step,[5,.001],[180.,.3])
                print(mode,n,log[-1],flush=True)
            params[mode] = p.tolist()
            data = gpu.call(mode=mode,save=True)['data']
            np.save(out/(mode+'.npy'),np.frombuffer(zlib.decompress(base64.b64decode(data)),np.float32).reshape(-1,4))
            (out/'fit.json').write_text(json.dumps(dict(params=params,logs=logs),indent=2))
        for case,(gap,speed,_) in SHOTS.items():
            for mode,p in params.items():
                q = np.asarray(sim(jnp.array(p),gap,speed))
                np.save(out/(case+'-'+mode+'.npy'),q)
                r = gpu.call(mode=mode,case=case,poses=q.tolist(),render=True)
                buf = zlib.decompress(base64.b64decode(r['rgb']))
                ff(['-y','-f','rawvideo','-s',f'{W}x{H}','-pix_fmt','rgb24','-r',str(FPS),'-i','-',
                    '-c:v','libx264rgb','-crf','0',str(out/(case+'-'+mode+'.mp4'))],buf)
            print('rendered',case,flush=True)
    finally:
        gpu.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out)
