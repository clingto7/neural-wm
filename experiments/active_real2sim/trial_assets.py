"""Public observation binding and renderer transport for developer trials."""
import gzip
import json
import os
import subprocess
import sys
import numpy as np

from geometry_ab import compact
from m34 import digest
from m36_worker import run
from m31_world import file_hash
from public_asset import gaussians

# Migration for the archived hy02 asset, before pair digests were embedded.
LEGACY = {'d038a6681cfa684609b149edaf222d0d13432c8910adfffd381d61cbac8edf05':
          'b357d1997398b49e1841640572cc2a5ddd1a0d8bc19604234598ccc50cf20182'}
ROOT='/KAIROS_vepfs-2/KAIROS_vepfs/liwenhao/agent/666777/active-real2sim'


def prepare(route,rows,frame,cache,out):
    world=compact(rows)
    pair=(frame['top'],frame['wrist'])
    key=digest(pair)
    if route=='compact':
        return world,'soft',run
    if route=='gaussian':
        data=gaussians(pair,world)[0]
        field,renderer='splats','splat'
    elif route in ('mesh','mesh-depth'):
        record=json.loads(cache.read_text())['world']
        checksum=file_hash(cache)
        source=record.get('pair_sha256',LEGACY.get(checksum))
        if source!=key or record['origin_m']!=world['origin_m']:
            raise ValueError('mesh source differs from current public camera pair')
        world.update(registration=record['registration'],cache_sha256=checksum)
        if route=='mesh':
            world.update(boxes_m=record['boxes_m'],proxy=record['proxy'])
        field,renderer,data='surface','raster',record['surface']
    else:
        raise ValueError('unknown route')
    world.update(pair_sha256=key,visual_sha256=digest(data),route=route)
    (out/'visual.json').write_text(json.dumps(data,allow_nan=False))
    return world,renderer,GpuFit(field,data)


def reduce_segment(lines):
    # Preserve all timestamps for load_clip's frame indices and all measured FK.
    packets=list(map(json.loads,lines))
    times=sorted({f['time_s'] for r in packets for f in
                  (r['samples']['top'] if 'samples' in r else [r['top']])})
    keep={times[i] for i in np.linspace(0,len(times)-1,min(16,len(times))).round().astype(int)}
    for r in packets:
        p=r.get('samples',r)
        p.pop('wrist',None)
        if 'samples' in r:
            p['top']=[f if f['time_s'] in keep else dict(time_s=f['time_s']) for f in p['top']]
    return [json.dumps(r,allow_nan=False)+'\n' for r in packets]


class GpuFit:
    def __init__(self,field,data):
        self.field,self.data=field,data

    def __call__(self,job):
        if job['op']!='advance':
            return run(job)
        payload=dict(job)
        for k in ('lines','previous'):
            if payload.get(k):
                payload[k]=reduce_segment(payload[k])
        payload['visual']=self.data
        payload['versions']=dict(radar=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
        device=int(os.environ['TRIAL_GPU'])
        python='env/bin/python' if self.field=='surface' else '../envs/pwm-first-round/bin/python'
        command=(f'cd {ROOT} && export CUDA_VISIBLE_DEVICES={device} TMPDIR=$PWD/tmp '
                 'TORCH_EXTENSIONS_DIR=$PWD/cache CUDA_CACHE_PATH=$PWD/cuda-cache '
                 'CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2 '
                 'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 && '
                 f'P=$PWD/{python} && cd code && $P -B experiments/active_real2sim/trial_assets.py')
        message=gzip.compress(json.dumps(payload,allow_nan=False).encode(),compresslevel=2)
        result=subprocess.run(['ssh','-o','ClearAllForwardings=yes','a800_new',command],
                              input=message,stdout=subprocess.PIPE,timeout=420,check=True)
        return json.loads(result.stdout)


def gpu_worker(job):
    field={'raster':'surface','splat':'splats'}[job['refinement']['renderer']]
    data=job.pop('visual')
    key=digest(data)
    for m in job['models']:
        if m['world']['visual_sha256']!=key:
            raise ValueError('visual artifact mismatch')
        m['world'][field]=data
    result=run(job)
    for m in result['models']:
        del m['world'][field]
    return result


if __name__=='__main__':
    from contextlib import redirect_stdout
    with redirect_stdout(sys.stderr):
        result=gpu_worker(json.loads(gzip.decompress(sys.stdin.buffer.read())))
    print(json.dumps(result,allow_nan=False))
