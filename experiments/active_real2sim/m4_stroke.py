"""Public forward-push primitive. Coordinates in the estimated body frame (SI)."""
import math

import numpy as np


def commands(xy_yaw, action):
    """Normalized lateral contact, lateral travel and forward travel in [-1, 1]."""
    x,y,a = map(float, xy_yaw)
    if not np.all(np.isfinite([x,y,a])) or not np.isfinite(action).all():
        raise ValueError("invalid stroke")
    contact, lateral, forward = np.clip(action,-1.,1.)
    c, s = math.cos(a), math.sin(a)
    def xy(dx,dy):
        return [float(x+c*dx-s*dy), float(y+s*dx+c*dy)]
    start = xy(.024*contact, -.164)
    end = xy(.024*contact+.065*lateral, -.012+.057*forward)
    def path(*waypoints):
        return dict(op="trajectory", level="L1", waypoints=[
            dict(steps=n, target=p) for n,p in waypoints])
    return [path((1050, [*start,.19]), (1450, [*start,.029])),
            path((1900, [*end,.029]), (1350, [*end,.19]), (1900,[0.,-.16,.19]))]
