"""Private reference generation. Only a constant-velocity test, no contact."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'motion_b'))
from fixture import render_cases, START, N, FPS

if __name__ == '__main__':
    dest = Path(sys.argv[1])
    dest.mkdir()
    q = np.tile([*START,1.,0.,0.,0.],(N,1))
    q[:,:3] += (np.arange(N)/FPS)[:,None]*[.63,-.14,-.31]
    render_cases(dest,dict(translation=[[q]]),{})
