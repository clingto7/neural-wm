"""Fixed method process. Public data only, with no RPC path arguments."""
import json
import sys
import subprocess
import tempfile

import numpy as np

from m35 import advance, compare


def run(job):
    if job.get("versions"):
        current = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        if current != job["versions"]["radar"]:
            raise RuntimeError("worker revision changed during trial")
    models = job['models']
    refinement = job.get('refinement')
    if job["op"]=="forecast":
        from m35 import _path, _masks, GRID_M
        path = _path(job["commands"],10 if refinement else 50)
        pose = np.eye(3)
        pose[:2,2] = job["origin"]
        predictions = []
        for model in models:
            masks = _masks(model,pose,path,impulse=bool(refinement))
            initial = np.asarray(list(next(masks)))
            for mask in masks:
                final = np.asarray(list(mask))
            predictions.append(dict(centroid_shift_m=((final.mean(0)-initial.mean(0))*GRID_M).tolist(),
                                    final_min_m=(final.min(0)*GRID_M).tolist(),
                                    final_max_m=(final.max(0)*GRID_M).tolist()))
        return dict(predictions=predictions, samples_per_model=(len(path)-1)//5+1 if refinement else len(path))
    poses = list(np.asarray(job['poses'], dtype=float))
    if job['op'] == 'compare':
        if len(models)==1:
            return dict(planned=job["commands"], pose=poses[0].tolist())
        return compare(models, poses, job['commands'], impulse=bool(refinement))
    if job['op'] != 'advance':
        raise ValueError('unknown operation')
    if len(models)==1:
        from m34 import calibrate
        selected, pose, info = calibrate(models[0],poses[0],job["lines"],refinement=refinement,previous=job.get("previous"))
        return dict(models=[selected], poses=[pose.tolist()],
                    diagnostics=dict(decision=job["decision"], evidence=info,
                                     selected=selected["belief"]["values"]))
    models, poses, info = advance(models, poses, job['lines'], job['decision'],refinement=refinement,previous=job.get("previous"))
    return dict(models=models, poses=[p.tolist() for p in poses], diagnostics=info)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir='../../..') as root:
        tempfile.tempdir = root
        print(json.dumps(run(json.load(sys.stdin)), allow_nan=False))
