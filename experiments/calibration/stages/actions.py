"""Frozen intervention set for the archived 5D models. SI, 30 Hz."""
from itertools import product

GAPS = (0., .08, .17, .25, .35, .52)
SPEEDS = (0., .19, .38, .55)
ACTIONS = {f'h{round(h*100):02d}_v{round(v*100):02d}': (h,v)
           for h,v in product(GAPS,SPEEDS)}
