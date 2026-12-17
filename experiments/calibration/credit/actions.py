"""Fresh C actions for 6E. Independent of 6D, calibration and selector inputs."""
from itertools import product

GAPS = (.04, .12, .16, .21, .29, .33, .40, .49)
SPEEDS = (-.43, -.16, 0., .26, .51)
ACTIONS = {f'h{round(h*100):02d}_v{round(v*100):+03d}': (h,v)
           for h,v in product(GAPS,SPEEDS)}
