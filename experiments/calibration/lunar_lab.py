"""Local interactive video lab. CUDA worker is released after each update."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from gravity import HZ, compare, serve, world
from lunar import FRAMES, TRUTH, dynamics
from lunar_video import GPU, CLIPS, ff, fit, record

MODES = dict(contact=[3], gravity=[2], box=[0,1], all=[0,1,2,3])


class Lab:
    def __init__(self, folder, remote):
        self.folder = folder
        self.remote = remote
        self.report = json.loads((folder/'joint.json').read_text())
        self.params = np.array(self.report['params'])
        self.clips = {name:folder/(name+'.mp4') for name in CLIPS}
        self.tmp = tempfile.TemporaryDirectory()
        self.sim, self.diff = dynamics()

    def simulate(self, action):
        models = [world(p[:3],p[3]) for p in self.params]
        return dict(params=self.params.tolist(),runs=compare(models,action,True),hz=HZ,
                    mesh=True,clips=list(self.clips))

    def clip(self, name):
        key, _, fmt = name.partition('.')
        path = self.clips[key]
        if fmt == 'mp4':
            return path.read_bytes(),'video/mp4'
        if fmt != 'png':
            raise KeyError
        sheet = ff(['-i',str(path),'-vf','tile=6x8','-frames:v','1',
                    '-f','image2pipe','-c:v','png','-'])
        return sheet,'image/png'

    def learn(self, action, stage, mode):
        if not 1 <= stage < len(self.params):
            raise ValueError
        indices = MODES[mode]
        a = (*action, 0., 24.)
        start = self.params[stage].copy()
        folder = Path(self.tmp.name)
        gpu = GPU(self.remote)
        try:
            path = folder/'observed.mp4'
            record(gpu,self.sim,TRUTH,a,path)
            # A fixed prefix avoids using any ground-truth contact event as a cue.
            prefix = 16 if mode == 'gravity' else 23
            warm,early = fit(gpu,self.diff,a,path,start,indices,prefix)
            p,row = fit(gpu,self.diff,a,path,warm,indices,len(FRAMES),baseline=start)
            row['calls'] += early['calls']
            row['prefix'] = early
            record(gpu,self.sim,start,a,folder/'before.mp4')
            record(gpu,self.sim,p,a,folder/'after.mp4')
        finally:
            gpu.close()
        for key in ('observed','before','after'):
            self.clips[key] = folder/(key+'.mp4')
        self.params = np.vstack((self.params[:7],p))
        return dict(stage=7,fit=row,prior=start.tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--sentry',action='store_true')
    parser.add_argument('--port',type=int,default=8768)
    args = parser.parse_args()
    serve(args.port,None,None,Lab(args.out,args.sentry))
