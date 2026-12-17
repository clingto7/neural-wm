"""One-way diagnostic. Oracle only for making and scoring the matched-renderer control."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from score import reference,rmse
from evidence import scene
from rigid import fit_rigid
from motion import FRAMES


def run(root):
    src = root/'cases/translation'
    s = scene(src)
    gt,labels = reference(src,s.keep,FRAMES)
    with np.load(root/'rigid/translation/geometry.npz') as data:
        np.testing.assert_array_equal(labels,data['groups'])
        ids = data['groups']
        predicted = data['dx'][:len(FRAMES)]
    synth = s.ref.clone()
    synth[0] = s.zero
    for i,t in enumerate(FRAMES):
        synth[t] = s.render(s.x+torch.from_numpy(gt[i]))
    report = {}
    for kind in ('reference','self'):
        if kind=='self':
            s.ref = synth
        def error(dx):
            return float(sum(s.residual(s.x+torch.from_numpy(d),t).square().sum()
                             for t,d in zip(FRAMES,dx)))
        fit = fit_rigid(s,ids)
        dx = fit['dx'][:len(FRAMES)]
        report[kind] = dict(truth_cost=error(gt),estimated_cost=error(predicted),
                            fitted_cost=error(dx),velocity=fit['params'].tolist(),
                            cm=rmse((gt-dx)[:,labels>0]))
    print(report)
    (root/'diagnose.json').write_text(json.dumps(report,indent=2))


if __name__ == '__main__':
    run(Path(sys.argv[1]))
