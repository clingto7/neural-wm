"""Reproduce the translation fit with no labels, auxiliary cameras or actions."""
from pathlib import Path
import tempfile
import shutil
import sys
import json
import numpy as np
from motion import train, MODES


def verify(root):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        tmp = Path(tmp)
        for name in ['multi.npz','view0.npz']:
            shutil.copyfile(root/'cases/translation'/name,tmp/name)
        train(tmp/'multi.npz',tmp/'view0.npz',tmp/'out')
        for mode in MODES:
            with np.load(tmp/'out'/f'{mode}.npz') as a, np.load(
                    root/'motion/translation'/f'{mode}.npz') as b:
                assert a.files == b.files
                for field in a.files:
                    np.testing.assert_array_equal(a[field],b[field])
    report = json.loads((root/'control/train.json').read_text())
    assert report['color'][0][0] > report['color'][-1][0]
    assert report['physics'][0][2] > min(row[2] for row in report['physics'])
    print('Isolated motion fits reproduced exactly. Physics and color losses decreased.')


if __name__ == '__main__':
    verify(Path(sys.argv[1]))
