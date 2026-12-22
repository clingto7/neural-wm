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
    poses = list(np.asarray(job['poses'], dtype=float))
    if job['op'] == 'compare':
        if len(models)==1:
            return dict(planned=job["commands"], pose=poses[0].tolist())
        return compare(models, poses, job['commands'])
    if job['op'] != 'advance':
        raise ValueError('unknown operation')
    if len(models)==1:
        from m34 import calibrate
        selected, pose, info = calibrate(models[0],poses[0],job["lines"])
        return dict(models=[selected], poses=[pose.tolist()],
                    diagnostics=dict(decision=job["decision"], evidence=info,
                                     selected=selected["belief"]["values"]))
    models, poses, info = advance(models, poses, job['lines'], job['decision'])
    return dict(models=models, poses=[p.tolist() for p in poses], diagnostics=info)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir='../../..') as root:
        tempfile.tempdir = root
        print(json.dumps(run(json.load(sys.stdin)), allow_nan=False))
