"""Measure time-constant and time-varying discrepancies of actual cached gsplat renders."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import spin_check as check


def decompose(pred,reference):
    diff = pred.astype(np.float64)-reference
    bias = diff.mean(axis=0)
    fixed = np.mean(bias**2)
    changing = np.mean((diff-bias)**2)
    np.testing.assert_allclose(fixed+changing,np.mean(diff**2))
    return dict(mae=np.mean(np.abs(diff)),fixed_mse=fixed,changing_mse=changing)


def run(archive,out):
    saved = json.loads((archive/'wide/results.json').read_text())
    world = archive/'full/world-g'
    old = json.loads((world/'evaluation.json').read_text())
    report = {}
    for case,(_,_,eye) in check.SHOTS.items():
        ref = check.video(archive/f'spin/{case}.mp4')
        poses = np.array(json.loads((archive/f'spin/{case}.json').read_text()))
        row = report[case] = {}
        for mode in 'PSJK':
            pred = check.video(archive/f'wide/{case}-{mode}.mp4')
            q = np.load(archive/f'wide/{case}-{mode}.npy')
            original = check.errors(q,poses,pred,ref,eye)
            for k,value in original.items():
                np.testing.assert_allclose(value,saved[case][mode][k],atol=1.e-6)
            row[mode] = dict(**decompose(pred,ref),cm=original['cm'],ball=original['ball_mae'])
        with np.load(world/f'{case}.npz') as f:
            target,_,_,physics,final = np.split(f['frames'],5,axis=2)
        for k,rgb in [('physics',physics),('final',final)]:
            data = decompose(rgb,target)
            # Cached 5G frames have already been rounded to 8 bits.
            assert abs(data['mae']-old[case][k]['mae'])<=.51
            row['5G_'+k] = data
        for key,data in row.items():
            print(case,key,np.round(list(data.values()),3))
    (out/'images.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
