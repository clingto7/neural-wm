"""Indoor transfer probe. Heights are initial gaps above the wooden tabletop (m)."""
W,H = 384,216
FPS,N = 30,31
TARGET = (0.,0.,.85)
HOME = (0.,-2.1,1.42)
SIDE = (1.24,-1.85,1.48)
CASES = {'train':(.44, HOME), 'low':(.285,HOME), 'side':(.285,SIDE)}
LIFT = (.18, 0., .24)


def footprint(view, radius=.074):
    import numpy as np
    # Pixel-center rays intersect the known tabletop, no observed masks.
    eye = np.array(view)
    z = np.array(TARGET)-eye
    z /= np.linalg.norm(z)
    x = np.cross(z,[0,0,1.])
    x /= np.linalg.norm(x)
    y = np.cross(z,x)
    v,u = np.mgrid[:H,:W]
    d = z+((u[...,None]+.5-W/2)*x+(v[...,None]+.5-H/2)*y)/(.95*W)
    p = eye+d*((.72-eye[2])/d[...,2:])
    return np.linalg.norm(p[...,:2]-[.46,.2],axis=2)<radius
