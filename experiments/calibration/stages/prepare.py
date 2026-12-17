"""Pack the synthetic single-room control. Keep privileged inputs out of reconstruction."""
from pathlib import Path
import sys
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'one_ball'))
from capture import START, View
from seed import seed as backproject


def copy_keys(src,dest,keys):
    with np.load(src) as f:
        np.savez_compressed(dest,**{k:f[k] for k in keys})


def pack(base,out):
    out.mkdir()
    static,control,test = [out/k for k in ('static','control','test')]
    for folder in (static,control,test):
        folder.mkdir()
    train = base/'impulse'
    seed = train/'multi.npz'
    cloud = backproject([train/f'static{i}.npz' for i in range(3)])
    order = np.random.default_rng(128).permutation(len(cloud['xyz_m']))
    with np.load(seed) as original:
        for key,value in cloud.items():
            np.testing.assert_array_equal(value[order],original[key])
    np.savez_compressed(static/'seed.npz',**{k:v[order] for k,v in cloud.items()})
    for i in range(3):
        copy_keys(train/f'static{i}.npz',static/f'{i}.npz',('rgb','V','K'))
    copy_keys(train/'truth-multi.npz',control/'membership.npz',('labels',))
    copy_keys(train/'view0.npz',control/'clip.npz',('rgb','V','K','t'))
    (control/'action.json').write_bytes((train/'action.json').read_bytes())
    # No held-out pixels or trajectories in the static or control directories.
    view = View([1.51,-1.47,1.78])
    image,_ = view.render(np.r_[START,1.,0.,0.,0.])
    np.savez_compressed(test/'held.npz',rgb=image,K=view.K,V=view.V)
    for name in ('impulse','reverse','velocity'):
        src = base/name
        assert (src/'multi.npz').read_bytes()==seed.read_bytes()
        action = json.loads((src/'action.json').read_text())
        (test/f'{name}.json').write_text(json.dumps(action))
        copy_keys(src/'truth-multi.npz',test/f'{name}.npz',('poses','hits'))
        copy_keys(src/'view1.npz',test/f'{name}_other.npz',('rgb','V','K'))
    with np.load(static/'seed.npz') as data:
        print('packed',len(data['xyz_m']),'anonymous seeds')


if __name__ == '__main__':
    pack(*map(Path,sys.argv[1:]))
