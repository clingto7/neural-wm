"""Fresh layout after freezing the 6I revisiting and stability rules."""
from pathlib import Path
import sys
import numpy as np
from discover_fresh import render_cases, move, export_inputs


def generate(out,obs):
    out.mkdir()
    obs.mkdir()
    a,b = np.array([-.31,.14,.65]),np.array([-.166,.14,.842])
    assert np.isclose(np.linalg.norm(a-b),.24)
    u,v = [-.52,.04,-.23],[.41,-.09,.24]
    c = [.23,.08,.12]
    slide = [-.56,-.1,0.]
    cases = dict(diverge=[[move(a,u)],[move(b,v)]],
                 shared=[[move(a,v),move(b,v)]],
                 wait=[[move(a,u,16)],[move(b,v,16)]],
                 release=[[move(a,[0.,0.,0.])],[move(b,v)]],
                 grounded=[[move(c,slide)]],pause=[[move(c,slide,15)]])
    render_cases(out,cases,{})
    export_inputs(out,obs,[('diverge',list(cases)[:4]),('grounded',list(cases)[4:])])


if __name__=='__main__':
    generate(*map(Path,sys.argv[1:]))
