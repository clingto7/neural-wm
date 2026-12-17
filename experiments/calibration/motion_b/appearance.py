"""Optional brightness tracking within a B2 group. No geometry class or action inputs."""
import numpy as np
from scipy.ndimage import gaussian_filter, minimum_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation



def refine(clips, xyz, labels, poses, pivots, project):
    # Match visible pixels on the same material from one frame to the next.
    # This incremental fit is sensitive to illumination change and occlusion.
    views = []
    for path in clips:
        with np.load(path) as d:
            views.append((d['K']@d['V'][:3], d['rgb']))
    refined = poses.copy()
    for k,pivot in enumerate(pivots):
        local = xyz[labels==k+1]-pivot
        if not len(local):
            continue
        r = Rotation.identity()
        delta = np.zeros(3)
        for t in range(1,len(poses)):
            start = r.apply(local)
            samples = []
            for matrix, frames in views:
                h,w = frames.shape[1:3]
                uv, z = project(start+poses[t-1,k,:3],matrix)
                x,y = np.floor(uv).astype(int).T
                j = np.flatnonzero((z>0)&(x>0)&(x<w-1)&(y>0)&(y<h-1))
                if not len(j):
                    continue
                nearest = np.full((h,w),np.inf)
                np.minimum.at(nearest,(y[j],x[j]),z[j])
                j = j[z[j] <= nearest[y[j],x[j]]+.001]
                # A local depth test keeps only the front of the splat cloud.
                j = j[z[j] < minimum_filter(nearest, size=5)[y[j],x[j]]+.02]
                if not len(j):
                    continue
                pad = 32
                l,top = max(0,x[j].min()-pad), max(0,y[j].min()-pad)
                crop = frames[t-1:t+1,top:y[j].max()+pad,l:x[j].max()+pad]
                lum = crop.astype('f') @ np.array([.3,.55,.15],dtype='f')
                pre, now = gaussian_filter(lum,(0,1.1,1.1))
                origin = [l+.5,top+.5]
                samples.append((matrix, start[j], now, origin, sample(pre,uv[j]-origin)))

            def error(d):
                rot = Rotation.from_rotvec(d)
                terms = [100*(d-delta)]
                for matrix,points,image,origin,previous in samples:
                    uv,_ = project(rot.apply(points)+poses[t,k,:3],matrix)
                    e = sample(image,uv-origin)-previous
                    terms.append(e / np.sqrt(1+(e/24)**2))
                return np.concatenate(terms)
            delta = least_squares(error,delta,max_nfev=12).x
            r = Rotation.from_rotvec(delta)*r
            refined[t,k,3:] = r.as_rotvec()
    return refined


def sample(image, uv):
    x,y = np.clip(uv, 0, np.array(image.shape[::-1])-1.001).T
    i,j = x.astype(int),y.astype(int)
    a,b = x-i,y-j
    return ((1-a)*(1-b)*image[j,i]+a*(1-b)*image[j,i+1]
            +(1-a)*b*image[j+1,i]+a*b*image[j+1,i+1])
