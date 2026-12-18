"""6I follow-up. Private generator for new, prescribed motion tests."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'motion_b'))
from fixture import render_cases, FPS, N

NAMES = ('separate','together','partial','slide2','axial','late','stopped')


def move(p,v,start=0):
    q = np.tile([*p,1.,0.,0.,0.],(N,1))
    q[:,:3] += np.maximum(np.arange(N)[:,None]-start,0)/FPS*v
    return q


def export_inputs(out,obs,groups):
    for key,names in groups:
        folder = obs/key
        folder.mkdir()
        for i in range(3):
            source = (out/key/f'static{i}.npz').read_bytes()
            assert all((out/n/f'static{i}.npz').read_bytes()==source for n in names)
            (folder/f'{i}.npz').write_bytes(source)
        for n in names:
            (folder/f'clip-{n}.npz').write_bytes((out/n/'view0.npz').read_bytes())


def generate(out,obs):
    out.mkdir()
    obs.mkdir()
    a,b = [.21,-.13,.77],[.21,-.13,1.01]
    v = [-.52,.12,.19]
    p = [-.18,.25,1.28]
    still = [0.,0.,0.]
    cases = dict(separate=[[move(a,[.26,.11,-.36])],[move(b,[-.39,-.07,.38])]],
                 together=[[move(a,v),move(b,v)]],
                 partial=[[move(a,still)],[move(b,[.29,.17,.46])]],
                 slide2=[[move([-.44,.17,.12],[.72,-.18,0.])]],
                 axial=[[move(p,[0.,-.72,0.])]],late=[[move(p,v,14)]],
                 stopped=[[move(p,still)]])
    render_cases(out,cases,{})
    export_inputs(out,obs,[('separate',NAMES[:3]),('slide2',NAMES[3:4]),('axial',NAMES[4:])])


if __name__=='__main__':
    generate(*map(Path,sys.argv[1:]))
