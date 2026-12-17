"""Offline 6F test. Equal reference paths from velocity and impulse interventions."""
import json
from pathlib import Path
import sys
import numpy as np

CAL = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CAL/'direct'),str(CAL/'one_ball')]
from capture import rollout, MASS
from dynamics import solver, DEFAULT

PLANAR = ((.35,.25),(-.55,.40),(.45,-.78),(-.88,-.45))
VERTICAL = (-.8,0.,.8)


def pairs():
    actions,reference,ticks = [],[],[]
    for x,y in PLANAR:
        for z in VERTICAL:
            vel = np.array([x,y,z])
            one = []
            for kind,vec in [('velocity_m_s',vel),('impulse_N_s',MASS*vel)]:
                action = dict(kind=kind,vector=vec.tolist())
                q,hits = rollout(**action)
                one.append(q[:,:3])
                actions.append(action)
                ticks.append(int(hits[0]))
            np.testing.assert_allclose(one[0],one[1],rtol=0.,atol=1.e-9)
            reference.extend(one)
    return actions,np.stack(reference),ticks


def rms(d):
    return 100*np.sqrt(np.square(d).sum(-1).mean(-1))


def evaluate(out):
    frozen = json.loads((out/'evaluation.json').read_text())
    actions,ref,ticks = pairs()
    run = solver()
    cache = {}
    def compare(p):
        key = tuple(p)
        if key not in cache:
            pred = np.stack([run(np.array(p),a)[0][:,:3] for a in actions])
            e = rms(pred-ref).reshape(-1,2)
            gap = rms(pred[0::2]-pred[1::2])
            cache[key] = dict(cm=e.mean(),velocity=e[:,0].mean(),impulse=e[:,1].mean(),
                              gap=gap.mean(),errors_cm=e.tolist(),gap_cm=gap.tolist())
        return cache[key]
    table = dict(initial=compare(DEFAULT))
    for case,items in frozen.items():
        table[case] = {k:compare(s['parameters']) for k,s in items.items()}
        print(case,{k:round(v['cm'],4) for k,v in table[case].items()},flush=True)
    report = dict(actions=actions,first_contact_ticks=ticks,results=table)
    (out/'paired.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    evaluate(Path(sys.argv[1]))
