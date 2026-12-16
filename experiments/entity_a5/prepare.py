"""Sensor export only. RGB-D at rest, RGB clips, calibrated cameras and releases."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
for kind,n in [('open',16),('solid',4)]:
    folder=Path(sys.argv[1])/kind
    def rgb(name):
        return np.asarray(Image.open(folder/name).convert('RGB'))
    for angle in [72,32]:
        np.save(folder/f'color{angle}.npy',rgb(f'bg{angle}.png'))
    for i in range(n):
        clips=[[rgb(f'{i}/v{a}-{t}.png') for t in (0,*range(7,25))] for a in [72,32]]
        np.save(folder/str(i)/'clip.npy',np.array(clips))
