"""Offline diagnostic only. Infer bounce times from sampled positions."""
import json
from pathlib import Path
import sys
import numpy as np
from room_cases import CASES,FPS
from room_probe import dynamics,ff


def describe(z,reference):
    low = np.where((z[1:-1]<z[:-2]) & (z[1:-1]<z[2:]))[0]+1
    low = low[z[low]<.83]
    velocity_error = np.diff(z-reference)*FPS
    return dict(minima=low.tolist(),rmse_cm=float(np.sqrt(np.mean((z-reference)**2))*100),
                velocity_rmse_mps=float(np.sqrt(np.mean(velocity_error**2))))


if __name__=='__main__':
    out = Path(sys.argv[1])
    fits = json.loads((out/'fits.json').read_text())
    sim,_ = dynamics()
    metrics = {}
    for case in ('train','low'):
        gap = CASES[case][0]
        ref = np.asarray(json.loads((out/(case+'.json')).read_text()))[:,2]
        row = metrics[case] = dict(reference=describe(ref,ref))
        for mode,b in [('initial',110.),('frozen',fits['frozen']['b']),('grow',fits['grow']['b'])]:
            row[mode] = describe(np.asarray(sim(b,gap))[:,2],ref)
    (out/'motion.json').write_text(json.dumps(metrics,indent=2))
    print(metrics)
    crops = np.concatenate([np.load(out/(case+'-crop.npy')) for case in ('train','side')])
    ff(['-y','-f','rawvideo','-s','320x160','-pix_fmt','rgb24','-i','-',
        '-vf','scale=1280:640:flags=neighbor','-frames:v','1',str(out/'detail.png')],crops.tobytes())
