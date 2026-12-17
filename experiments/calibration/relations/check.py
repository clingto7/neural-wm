"""Audit per-condition arrays, data isolation, matched cases and frozen transfer."""
import json
from pathlib import Path
import sys
import shutil
import tempfile
import numpy as np
from fresh import compare
from group import assign
from evidence import SCENES,folder
from score import partition


def check(base,root):
    for sub in ['rigid','wide','fine','static','fresh','early','relative']:
        report = json.loads((root/f'{sub}.json').read_text())
        for name,methods in report.items():
            for method in methods:
                with np.load(root/sub/name/f'{method}.npz') as f:
                    assert all(np.isfinite(f[key]).all() for key in f.files)
                    assert f['groups'].max()==len(f['params'])
                    assert len(f['history'])==(100 if len(f['params']) else 0)
                    assert not f['dx'][:,f['groups']==0].any()
                    if name=='transfer':
                        with np.load(root/sub/'split'/f'{method}.npz') as ref:
                            np.testing.assert_array_equal(f['groups'],ref['groups'])
    for a,b in [('cases/split','cases/joined'),('unseen/tilted','unseen/rigid_pair')]:
        assert (root/a/'multi.npz').read_bytes()==(root/b/'multi.npz').read_bytes()
        with np.load(root/a/'view0.npz') as first,np.load(root/b/'view0.npz') as other:
            np.testing.assert_array_equal(first['rgb'][0],other['rgb'][0])
            assert not np.array_equal(first['rgb'][1:],other['rgb'][1:])

    sweep = {}
    for name in SCENES:
        if name=='still':
            continue
        src = folder(base,root,name)
        with np.load(root/f'evidence/{name}.npz') as f:
            v,keep = f['velocity'],f['keep']
        with np.load(src/'multi.npz') as f:
            x = f['xyz_m'][keep].astype(float)
        with np.load(src/'truth-multi.npz') as f:
            labels = f['labels'][keep]
        sweep[name] = {str(tau):partition(assign(x,v,'links',tau),labels)['iou']
                       for tau in (.15,.25,.35,.45,.55,.65)}
    (root/'thresholds.json').write_text(json.dumps(sweep,indent=2,allow_nan=False))

    with tempfile.TemporaryDirectory(dir=root) as work:
        work = Path(work)
        for key in ('multi.npz','view0.npz'):
            shutil.copyfile(root/'unseen/tilted'/key,work/key)
        compare(work,work/'fits')
        for mode in ('geometry','slots2','slots4','soft','links'):
            with np.load(work/'fits'/f'{mode}.npz') as result, np.load(
                    root/'fresh/tilted'/f'{mode}.npz') as expected:
                assert result.files==expected.files
                for field in result.files:
                    np.testing.assert_array_equal(result[field],expected[field])
    print('Checks passed. All five tilted fits reproduced exactly.')


if __name__ == '__main__':
    check(*map(Path,sys.argv[1:]))
