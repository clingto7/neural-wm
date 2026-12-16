"""Offline diagnostic only. Render held-out trajectories and check oracle-parameter floor."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from run import initialize,solve,oracle,TEST
from model import MARGIN

for engine in ('rail','mj'):
    root = Path(sys.argv[1])/('test-'+engine)
    data = json.loads((root/'results.json').read_text())
    truth = np.asarray(data['private']['params'])
    two = np.asarray(data['private']['split'])
    e = initialize(np.load(root/'observed.npz')['g'])
    ref = np.array([[oracle.trajectory(p,b,a,engine) for a in TEST]
                    for p,b in zip(truth,two)])
    record = {'reference':ref[1]}
    for key in ['initial','A','properties','structure','joint','incremental','private']:
        p = torch.tensor(data[key]['params'],dtype=torch.float64)
        decision = np.asarray(data[key]['split'])
        d = np.where(decision[:,None,None,None],solve(p,e,TEST,True).numpy(),
                     solve(p,e,TEST,False).numpy())
        err = np.sqrt(np.mean((d-ref)**2,axis=(2,3)))*100
        if key!='private':
            np.testing.assert_allclose(err,data[key]['cm'])
        if key=='private':
            print(engine,'truth-parameter RMSE by action (cm)',err[two].mean(0),err[two].mean())
        record[key] = d[1]
    assert np.all(np.abs(data['A']['gap'])<=MARGIN)
    assert np.all(np.equal(data['joint']['split'],two))
    np.savez(root/'example.npz',**record)
