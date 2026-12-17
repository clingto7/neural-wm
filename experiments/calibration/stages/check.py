"""Local checks. No replacement renderer or Gaussian calibration on CPU."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from gs import seed,camera,place,fields,learnable,constrain,SCHEDULES,starts
from actions import ACTIONS


def check(out):
    root = out/'room'
    g = json.loads((out/'grid.json').read_text())
    assert len(ACTIONS)==len(g['metrics'])==24
    assert max(g['parity'].values())<1.e-6
    for action in ACTIONS:
        assert np.isfinite([r['cm'] for r in g['metrics'][action].values()]).all()
    images = json.loads((out/'images.json').read_text())
    assert set(images)=={'train','side','slow','roll'}
    xyz = seed(root/'static/seed.npz','cpu')
    cases = dict(starts(xyz))
    for i in range(4):
        torch.testing.assert_close(cases['clean'][i],cases['tint'][i])
    assert not torch.equal(cases['clean'][4],cases['tint'][4])
    active,opt = learnable(xyz,1.)
    with torch.no_grad():
        active[0].add_(.04)
    constrain(active,xyz)
    assert (active[0]-xyz[0]).abs().max()<.01201
    x,q,s,o,c = fields(xyz)
    ids = torch.from_numpy(np.load(root/'control/membership.npz')['labels']>0)
    assert 0<ids.sum()<len(ids)==len(x)
    start = x.new_tensor([-.35,0.,1.05])
    pose = torch.cat((start,x.new_tensor([1.,0.,0.,0.]))).requires_grad_()
    y,r = place(x,q,ids,pose,start)
    torch.testing.assert_close(y,x)
    torch.testing.assert_close(r,q)
    y[:,1].sum().backward()
    assert pose.grad[1]==ids.sum()
    for i in range(3):
        still,_ = camera(root/f'static/{i}.npz','cpu')
        assert still.shape==(216,384,3)
    first,cam = camera(root/'static/0.npz','cpu')
    clip,view = camera(root/'control/clip.npz','cpu')
    torch.testing.assert_close(first,clip[0])
    torch.testing.assert_close(cam,view)
    for name,schedule in SCHEDULES.items():
        n = 64 if name=='joint64' else 32
        assert schedule.count('P')+schedule.count('J')==n
        assert schedule.count('V')+schedule.count('J')==(0 if name=='physics' else n)
    assert SCHEDULES['physical_first'].startswith(SCHEDULES['physics'])
    assert SCHEDULES['joint64'].startswith(SCHEDULES['joint32'])
    print('Archived controls, 24 new interventions, staged inputs and pose derivative passed.')


if __name__ == '__main__':
    check(Path(sys.argv[1]))
