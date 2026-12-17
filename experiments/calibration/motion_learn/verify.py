"""Refit in an empty directory using only the two allowed inputs per training scene."""
from pathlib import Path
import tempfile
import shutil
import sys
import numpy as np
from temporal import train


def verify(root):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        tmp = Path(tmp)
        for name in ('touchA','touchB'):
            for f in ('multi.npz','view0.npz'):
                shutil.copyfile(root/'controls'/name/f,tmp/f)
            train(tmp/'multi.npz',tmp/'view0.npz',tmp/'out.npz')
            with np.load(tmp/'out.npz') as new, np.load(root/'temporal'/f'{name}.npz') as original:
                for key in new.files:
                    np.testing.assert_array_equal(new[key],original[key])
            print(name,'all six fields and two baselines reproduced')


if __name__ == '__main__':
    verify(Path(sys.argv[1]))
