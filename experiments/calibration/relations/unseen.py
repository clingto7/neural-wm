"""Fresh controls fixed after development. No learner imports the generator."""
from pathlib import Path
import sys
import numpy as np
from cases import render_cases,N,FPS


def generate(dest):
    dest.mkdir()
    def move(p,v):
        q = np.tile([*p,1.,0.,0.,0.],(N,1))
        q[:,:3] += np.arange(N)[:,None]/FPS*v
        return q

    a,b = np.array([-.24,.11,.73]),np.array([-.048,.11,.874])
    # Separation (.192,0,.144) has length .24 m.
    assert np.isclose(np.linalg.norm(a-b),.24)
    common = [.39,-.07,.27]
    render_cases(dest,dict(
        tilted=[[move(a,[-.42,-.08,-.32])],[move(b,[.48,.06,.36])]],
        rigid_pair=[[move(a,common),move(b,common)]],
        floor=[[move([.39,-.19,.12],[-.61,.045,0.])]],
        tandem=[[move([-.31,.24,.71],common)],[move([.26,.19,.68],common)]],
    ),{})
    assert (dest/'tilted/multi.npz').read_bytes()==(dest/'rigid_pair/multi.npz').read_bytes()


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
