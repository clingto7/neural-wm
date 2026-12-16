"""5D stress test. Same train clip and held-out actions as 5C."""
import base64,json,sys,time,zlib
from pathlib import Path
import numpy as np
from spin_probe import RoomGPU,WORKER,dynamics,SHOTS,jnp,decode,ff,FPS,W,H

def run(root,gated=False):
    out = root/('gated' if gated else 'wide')
    out.mkdir(exist_ok=True)
    sim,diff = dynamics()
    initial = [110.,.006,9.81,40000.,.18]
    j,q = map(np.asarray,diff(jnp.array(initial),.44,.67))
    stats = dict(jnorm=np.linalg.norm(j,axis=(0,1)).tolist(),
                 double_mass_max=float(np.max(abs(q-sim(jnp.array(initial).at[4].set(.36),.44,.67)))))
    params,logs = {},{}
    gpu = RoomGPU(WORKER.replace('room_worker','spin_worker')+' --wide')
    try:
        raw = decode(root/'spin/train.mp4')
        gpu.call(target=base64.b64encode(zlib.compress(raw,1)).decode())
        for mode in (('J',) if gated else ('P','S','J','K')):
            if mode!='K':
                gpu.call(mode=mode,reset=True)
            p = np.array(params.get({'S':'P','K':'J'}.get(mode),initial))
            t = time.monotonic()
            log = logs[mode] = []
            for n,steps,lr in [(15,22,8.),(23,12,2.),(31,12,.6)]:
                m,v = np.zeros(5),np.zeros(5)
                use = np.ones(5,bool)
                if gated:
                    from sensitivity import gate,NAMES
                    j0,q0 = map(np.asarray,diff(jnp.array(p),*SHOTS['train'][:2]))
                    check = stats[str(n)] = gate(q0,j0,p,n)
                    use = np.array([a in check['representatives'] for a in NAMES])
                    print('using',check['representatives'],flush=True)
                for k in range(1,steps+1):
                    j,q = map(np.asarray,diff(jnp.array(p),*SHOTS['train'][:2]))
                    r = gpu.call(mode=mode,case='train',edit=mode!='P',poses=q[:n].tolist())
                    grad = np.einsum('ijk,ij->k',j[:n],np.asarray(r['grad']))
                    log.append([n,*p,r['loss'],*grad,r['appearance_grad']])
                    if not np.isfinite(log[-1]).all():
                        raise ValueError(log[-1])
                    if mode!='S':
                        grad = grad*use
                        m = .8*m+.2*grad
                        v = .95*v+.05*grad**2
                        step = (m/(1-.8**k))/(np.sqrt(v/(1-.95**k))+1e-10)
                        rate = min(lr,.3) if mode=='K' else lr
                        p = np.clip(p-rate*np.array([1.,.00024,.004,100.,.002])*step,
                                    [5,.001,1,10000,.05],[180.,.3,15,90000,1])
                print(mode,n,p,r['loss'],flush=True)
            params[mode] = p.tolist()
            stats[mode] = dict(seconds=time.monotonic()-t,**gpu.call(mode=mode,save=True))
            (out/'fit.json').write_text(json.dumps(dict(params=params,logs=logs,stats=stats),indent=2))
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
    run(Path(sys.argv[1]),'--gated' in sys.argv)
