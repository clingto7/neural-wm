"""Fresh touch controls. Three clips with exactly the same anonymous reconstruction."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'motion_b'))
from fixture import render_cases, N, FPS


def generate(dest):
    t = np.arange(N)/FPS
    left = np.tile([-.17,.04,.84,1.,0.,0.,0.],(N,1))
    right = left.copy()
    right[:,0] += .24
    a = left.copy()
    a[:,:3] += t[:,None]*[-.51,.06,-.34]
    b = right.copy()
    b[:,:3] += t[:,None]*[.50,-.08,.32]
    render_cases(dest,dict(touchA=[[a],[right]], touchB=[[left],[b]],
                           split=[[a],[b]]),{})
    for name in ('touchB','split'):
        assert (dest/name/'multi.npz').read_bytes() == (dest/'touchA/multi.npz').read_bytes()


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
