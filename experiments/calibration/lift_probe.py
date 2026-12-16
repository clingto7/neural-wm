"""One clip, two calibration paths. No Blender pose labels until scoring."""
import argparse
import base64
import json
from pathlib import Path
import zlib
import numpy as np
from room_cases import CASES, footprint, W,H,N,FPS
from room_probe import RoomGPU, WORKER, dynamics, fit, score, decode, ff


class LiftGPU(RoomGPU):
    mode = 'frozen'

    def call(self, **args):
        return super().call(mode=self.mode,**args)


def compare(gpu,sim,out,b):
    metrics = {}
    for case,(gap,eye) in CASES.items():
        def array(raw):
            return np.frombuffer(raw,np.uint8).reshape(N,H,W,3)
        target = array(decode(out/(case+'.mp4')))
        mask = footprint(eye)
        far = ~footprint(eye,.145)
        row = metrics[case] = dict(pixels=int(mask.sum()))
        clips = [target]
        for mode in ('frozen','edit','grow'):
            gpu.mode = mode
            r = gpu.call(case=case,centers=np.asarray(sim(b,gap)).tolist(),render=True)
            pred = array(zlib.decompress(base64.b64decode(r['rgb'])))
            clips.append(pred)
            err = np.abs(pred.astype(float)-target)
            row[mode] = dict(exposed=err[9:,mask].mean(),covered=err[0,mask].mean(),
                             outside=err[:,far].mean())
        print(case,row,flush=True)
        ff(['-y','-f','rawvideo','-s',f'{4*W}x{H}','-pix_fmt','rgb24','-r',str(FPS),'-i','-',
            '-vf','setpts=3*PTS','-c:v','libx264','-pix_fmt','yuv420p','-crf','12',
            '-movflags','+faststart',str(out/(case+'-table.mp4'))],np.concatenate(clips,2).tobytes())
        y,u = [int(a.mean()) for a in np.where(mask)]
        crop = np.concatenate([c[14,y-50:y+30,u-40:u+40] for c in clips],1)
        np.save(out/(case+'-crop.npy'),crop)
    return metrics


def run(out):
    sim,diff = dynamics()
    gpu = LiftGPU(WORKER.replace('room_worker','lift_worker'))
    try:
        movie = out/'train.mp4'
        gpu.call(target=base64.b64encode(zlib.compress(decode(movie),1)).decode())
        for mode in ('edit','grow'):
            gpu.mode = mode
            r = gpu.call(case='train',learn=True,centers=np.asarray(sim(110.,.44))[:9].tolist())
            data = np.frombuffer(base64.b64decode(r['patch']),np.float32).reshape(r['n'],14)
            np.save(out/(mode+'.npy'),data)
            print(mode,len(data),flush=True)
        result = {}
        for mode in ('frozen','grow'):
            gpu.mode = mode
            b,log = fit(gpu,diff,movie)
            result[mode] = dict(b=b,log=log)
            (out/'fits.json').write_text(json.dumps(result,indent=2))
        result['physics'] = score(gpu,sim,out,b)
        result['table'] = compare(gpu,sim,out,b)
        (out/'results.json').write_text(json.dumps(result,indent=2))
    finally:
        gpu.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out)
