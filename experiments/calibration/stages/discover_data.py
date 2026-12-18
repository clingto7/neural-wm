"""6I. Prepare public RGB-D / RGB observations only, grouped by shared static input."""
from hashlib import sha256
from pathlib import Path
import shutil
import sys

import numpy as np


def sources(base,rel):
    return dict(impulse=base/'impulse', still=base/'still', bent=base/'bent',
                split=rel/'cases/split', joined=rel/'cases/joined', transfer=rel/'cases/transfer',
                tilted=rel/'unseen/tilted', rigid_pair=rel/'unseen/rigid_pair',
                floor=rel/'unseen/floor', tandem=rel/'unseen/tandem')


def pack(base,rel,out):
    out.mkdir()
    seen = {}
    for name,src in sources(base,rel).items():
        images = [src/f'static{i}.npz' for i in range(3)]
        digest = sha256(b''.join(p.read_bytes() for p in images)).hexdigest()
        key = seen.setdefault(digest,name)
        folder = out/key
        if key==name:
            folder.mkdir()
            for i,path in enumerate(images):
                with np.load(path) as a:
                    assert set(a.files)=={'rgb','z','K','V'}
                shutil.copyfile(path,folder/f'{i}.npz')
        with np.load(src/'view0.npz') as clip:
            assert set(clip.files)=={'rgb','K','V','t'}
            with np.load(images[0]) as ref:
                np.testing.assert_array_equal(ref['rgb'],clip['rgb'][0])
        shutil.copyfile(src/'view0.npz',folder/f'clip-{name}.npz')
        print(name,key,digest[:12])


if __name__=='__main__':
    pack(*map(Path,sys.argv[1:]))
