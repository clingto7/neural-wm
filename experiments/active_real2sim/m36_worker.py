"""Fixed method process. Public data only, with no RPC path arguments."""
import json
import sys
import tempfile

import numpy as np

from m35 import advance, compare


def run(job):
    models = job['models']
    poses = list(np.asarray(job['poses'], dtype=float))
    if job['op'] == 'compare':
        return compare(models, poses, job['commands'])
    if job['op'] != 'advance':
        raise ValueError('unknown operation')
    models, poses, info = advance(models, poses, job['lines'], job['decision'])
    return dict(models=models, poses=[p.tolist() for p in poses], diagnostics=info)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir='../../..') as root:
        tempfile.tempdir = root
        print(json.dumps(run(json.load(sys.stdin)), allow_nan=False))
