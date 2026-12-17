"""Prescribed tangential slide with a patch of the object touching the floor."""
from cases import render_cases, N, FPS
from pathlib import Path
import numpy as np
import sys

if __name__ == '__main__':
    q = np.tile([-.17,.04,.12,1.,0.,0.,0.],(N,1))
    q[:,:3] += (np.arange(N)[:,None]/FPS)*[.5,.1,0.]
    render_cases(Path(sys.argv[1]),{'slide':[[q]]},{})
