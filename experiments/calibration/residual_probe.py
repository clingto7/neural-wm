"""Diagnostic ranking of static image residuals. No geometry input to propose()."""
import json,sys,subprocess
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from room_cases import H,W,N,HOME,TARGET
sys.path.insert(0,str(Path.home()/'ws/interactive-gs'))
from scene import camera


def propose(target,pred):
    score = gaussian_filter(np.median(np.abs(target.astype(float)-pred).mean(3),axis=0),3)
    y,x = np.ogrid[:H,:W]
    peaks = []
    for _ in range(10):
        j,i = np.unravel_index(score.argmax(),score.shape)
        peaks.append([int(i),int(j),float(score[j,i])])
        score[(x-i)**2+(y-j)**2<=16**2] = -1
    return peaks


def evaluate(peaks):
    V,K = camera(HOME,TARGET,W,H)
    result = {}
    for key,p in [('ball',[.22,-.1,.72]),('cup',[.46,.2,.72])]:
        xyz = K@(V[:3,:3]@p+V[:3,3])
        uv = xyz[:2]/xyz[2]-.5
        d = np.linalg.norm(np.asarray(peaks)[:,:2]-uv,axis=1)
        result[key] = dict(uv=uv.tolist(),nearest_rank=int(d.argmin()+1),distance=float(d.min()))
    return dict(peaks=peaks,checks=result)


def read(path,width=W):
    raw = subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(path),'-pix_fmt','rgb24','-f','rawvideo','-'])
    return np.frombuffer(raw,np.uint8).reshape(N,H,width,3)


if __name__=='__main__':
    root = Path(sys.argv[1])
    film = read(root/'lift/train-table.mp4',4*W)
    data = {'lift':evaluate(propose(film[:,:,:W],film[:,:,W:2*W])),
            'spin':evaluate(propose(read(root/'spin/train.mp4'),read(root/'spin/train-C.mp4')))}
    print(data)
    (root/'spin/residuals.json').write_text(json.dumps(data,indent=2))
