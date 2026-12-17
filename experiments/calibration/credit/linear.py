"""Check whether projected local derivatives predict finite changes on A and B."""
import json
from pathlib import Path
import sys
import numpy as np
from choose import SHOTS, sensitivity, dynamics, project, j


def rms(z):
    return float(np.sqrt((z*z).sum(1).mean()))


def run(out):
    data = json.loads((out/'choices.json').read_text())
    sim,diff = dynamics()
    start,end = [np.asarray(data['archive'][k]) for k in 'JK']
    result = {}
    for key in ('A','B'):
        shot = data[key]['shot']
        h,v,eye = SHOTS[shot]
        def uv(p):
            return project(np.asarray(sim(j.asarray(p),h,v))[:,:3],eye)
        origin = uv(start)
        obs = data['tracks'][key]
        jac = sensitivity(start,shot,diff)/(.1*start)
        # Numerical audit of the local projected derivatives, never used for fitting.
        for i,step in enumerate(np.diag(start*1.e-7)):
            numerical = (uv(start+step)-uv(start-step))/2
            np.testing.assert_allclose(jac@step,numerical,rtol=1.e-3,atol=1.e-7)
        cases = {}
        for tag,candidate in data['subset'].items():
            linear = jac@(candidate-start)
            actual = uv(candidate)-origin
            np.testing.assert_allclose(rms(origin+actual-obs),data[key]['subset_px'][tag])
            cases[tag] = dict(predicted_px=rms(linear),actual_px=rms(actual),
                              error_px=rms(linear-actual),
                              predicted_score=rms(origin+linear-obs),
                              actual_score=rms(origin+actual-obs))
        pick = min(cases,key=lambda t:cases[t]['predicted_score'])
        result[key] = dict(predicted_pick=pick,actual_pick=data[key]['subset_pick'],cases=cases)
        print(key,pick,data[key]['subset_pick'])
        for t in ('1000','0100','0010','0001','1111'):
            print(t,np.round(list(cases[t].values()),5))
    (out/'linear.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    run(Path(sys.argv[1]))
