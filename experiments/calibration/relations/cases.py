"""Private generator. Initial images are byte-identical across the touch controls."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'motion_b'))
from fixture import render_cases, START, N, FPS


def generate(root):
    root.mkdir()
    t = np.arange(N)[:,None]/FPS

    def path(origin, velocity):
        q = np.tile([*origin, 1.,0.,0.,0.],(N,1))
        q[:,:3] += t*velocity
        return q

    a,b = [-.17,.04,.84],[.07,.04,.84]
    left,right = [-.51,.06,-.34],[.50,-.08,.32]
    common = [.47,-.15,-.24]
    group = path(a,common)
    # A single compound moves rigidly; the independent case moves apart.
    render_cases(root,dict(translation=[[path(START,[.63,-.14,-.31])]],
                           joined=[[group,path(b,common)]],
                           split=[[path(a,left)],[path(b,right)]],
                           transfer=[[path(a,[-.39,-.11,.42])],[path(b,[.53,.1,-.28])]]),{})
    for name in ('joined','transfer'):
        assert (root/name/'multi.npz').read_bytes()==(root/'split/multi.npz').read_bytes()


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
