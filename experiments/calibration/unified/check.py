"""Offline evaluation; never used by the app or appearance fitting."""
from pathlib import Path
import json,sys
import numpy as np
from world import World,ACTIONS

def check(root):
    w=World(root/'unified')
    report={}
    for i,meta in enumerate(w.maps):
        row=report[i]={}
        for act,case in zip(ACTIONS,['train','slow','roll']):
            ref=np.array(json.loads((root/'spin'/(case+'.json')).read_text()))
            row[act]=[]
            for fit in (0,1):
                q=w.trace(i,fit,act)
                assert np.isfinite(q).all() and np.array_equal(q,w.trace(i,fit,act))
                error=q[:,:3]-ref[:,:3]
                row[act].append(float(np.linalg.norm(error)/np.sqrt(len(q))*100))
        drop=w.advance(i,1,'drop',ticks=480)
        row['supports']=[z>.69 for z in drop['q'][2::7]]
        assert row['supports']==[False,i>=1,i>=2,True]
        pair=w.advance(i,1,'pair',ticks=480)
        assert (pair['hit'] is not None)==(i>=1)
        row['impact_ms']=None if pair['hit'] is None else pair['hit']*1000/960
        row['offset_cm']=(pair['q'][7]-.22)*100
        assert np.isclose(w.advance(i,1,'roll',impulse=[0,.036,0,0])['v'][0],.76)
        assert w.advance(i,1,'pair',drag=[1,.5,.1,1.])['q'][7:10]==[.5,.1,1.]
    print(report)
    (w.path/'checks.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    check(Path(sys.argv[1]))
