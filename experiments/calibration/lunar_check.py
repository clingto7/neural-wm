"""Regression checks and three-way replay on a frozen off-centre shot."""
import argparse
import json
from pathlib import Path

import numpy as np
from lunar import FRAMES, IMPACT, TESTS, TRUTH, dynamics
from lunar_video import GPU, decode, ff, fit, record


def check(out, remote):
    results = json.loads((out/'joint.json').read_text())
    params = np.array(results['params'])
    sim, diff = dynamics()
    gpu = GPU(remote)
    try:
        # Last frame at t=0.3 s, still before first contact for this shot.
        p, row = fit(gpu,diff,IMPACT,out/'impact.mp4',params[4],[3],10)
        np.testing.assert_array_equal(p,params[4])
        assert row['grad'] == [0.]
        assert results['log'][3]['grad'][0] != 0
        paths = []
        for name,p in zip(('reference','prior','fitted'),(TRUTH,params[4],params[5])):
            path = out/(name+'.mp4')
            record(gpu,sim,p,(*TESTS[0],0.,24.),path)
            paths.append(path)
    finally:
        gpu.close()
    rgb = [np.frombuffer(decode(path),np.uint8).astype(float)/255 for path in paths]
    errors = [np.mean((x-rgb[0])**2) for x in rgb[1:]]
    print('Off-centre RGB MSE before and after',errors)
    assert errors[1]<errors[0]
    for i in range(len(TESTS)):
        before, after = [np.array(results['scores'][s][i]['cm']) for s in (4,5)]
        assert (after<before).all(), (i,before,after)
    ff(['-y',*[part for path in paths for part in ('-i',str(path))],
        '-filter_complex','hstack=inputs=3,setpts=3*PTS','-c:v','libx264','-pix_fmt','yuv420p',
        '-crf','12','-movflags','+faststart',str(out/'comparison.mp4')])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--sentry',action='store_true')
    args = parser.parse_args()
    check(args.out,args.sentry)
