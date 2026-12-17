"""Only two input files per trial. No evaluation imports."""
from pathlib import Path
import sys
from learn import train

if __name__ == '__main__':
    inputs,extra,out = map(Path,sys.argv[1:])
    out.mkdir()
    for name in ('impulse','pair','left','right','still','bent','late','velocity','crossing','touchA','touchB','split'):
        d = (extra if (extra/name).exists() else inputs)/name
        train(d/'multi.npz',d/'view0.npz',out/f'{name}.npz')
